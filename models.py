# models.py
import torch

class MLPForward(torch.nn.Module):
    # input coordinates -> output dist over channels, total
    def __init__(self, in_dim, dist_dim, hidden=256, depth=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU()]
            d = hidden
        self.backbone = torch.nn.Sequential(*layers)
        self.head_dist = torch.nn.Linear(hidden, dist_dim) # dist = occupancy distribution
        #self.head_tot  = torch.nn.Sequential(torch.nn.Linear(hidden,1), torch.nn.Softplus())

    def forward(self, x):
        h = self.backbone(x)
        dist = self.head_dist(h) #torch.softmax(self.head_dist(h), dim=1)
        #tot  = self.head_tot(h)
        return dist #, tot

class MLPInverse(torch.nn.Module):
    # input (normalized) occupancy, single time parameter per channel -> coords (rho, cphi, sphi, z)
    def __init__(self, in_dim, out_dim=4, hidden=128, depth=3):
        super().__init__()
        layers, d = [], in_dim
        #hidden = hidden*2
        for _ in range(depth): # create $depth intermediate layers before output
            #hidden = hidden//2
            layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU()]
            d = hidden
        self.backbone = torch.nn.Sequential(*layers)
        self.head = CylindricalOutputHead(hidden, z_min=-3.374, z_max=2.75)
        
    def forward(self, x): return self.head(self.backbone(x))

class MLPInverse_simple(torch.nn.Module):
    # input (normalized) occupancy (and optional known coord features) -> coords (rho, phi, z)
    def __init__(self, in_dim, out_dim=4, hidden=256, depth=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth): # create $depth intermediate layers before output
            layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU()] # first layer takes in_dim, converts to $hidden dimensionality ...ReLU = max(0,x) activation function
            d = hidden
            hidden = hidden//2
        self.backbone = torch.nn.Sequential(*layers)
        self.head = torch.nn.Linear(hidden, out_dim)

    def forward(self, x): return self.head(self.backbone(x))

class MLPInverse_Reduced(torch.nn.Module):
    # input (normalized) occupancy (and optional known coord features) -> coords (rho, z)
    def __init__(self, in_dim, out_dim=2, hidden=128, depth=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth): # create $depth intermediate layers before output
            layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU()]
            d = hidden
        self.backbone = torch.nn.Sequential(*layers)
        self.head = CylindricalReducedOutputHead(hidden, z_min=-3.374, z_max=2.75)

    def forward(self, x): return self.head(self.backbone(x))

class MLPInverse_Cartesian(torch.nn.Module):
    # input (normalized) occupancy (and optional known coord features) -> coords (rho, cphi, sphi, z)
    def __init__(self, in_dim, out_dim=3, hidden=256, depth=3):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth): # create $depth intermediate layers before output
            layers += [torch.nn.Linear(d, hidden), torch.nn.ReLU()] # first layer takes in_dim, converts to $hidden dimensionality ... ReLU = max(0,x) activation function
            d = hidden
            hidden = hidden//2
        self.backbone = torch.nn.Sequential(*layers)
        self.head = CartesianOutputHead(hidden, xy_min=-4.27,xy_max=4.27, z_min=-3.374, z_max=2.75)
            
    def forward(self, x): return self.head(self.backbone(x))

class CylindricalOutputHead(torch.nn.Module):
    def __init__(self, penultimate_dim, z_min=-3.374, z_max=2.75,padding=0.15):
        super().__init__()
        z_range = z_max - z_min
        self.z_min = z_min - padding*z_range
        self.z_max = z_max + padding*z_range
        self.z_range = self.z_max - self.z_min

        # 4 raw outputs: r_raw, sin_raw, cos_raw, z_raw
        self.linear = torch.nn.Linear(penultimate_dim, 4)

    def forward(self, x):
        r_raw, cos_raw, sin_raw, z_raw = self.linear(x).unbind(dim=-1)

        # r: must be >= 0, unbounded above
        r = torch.nn.functional.softplus(r_raw)

        # sin/cos: leave linear, normalize so they lie on unit circle
        # (this also makes atan2 well-behaved)
        norm = torch.sqrt(sin_raw**2 + cos_raw**2 + 1e-8)
        cos_phi = cos_raw / norm
        sin_phi = sin_raw / norm

        # z: constrained to [z_min, z_max] -> scaled sigmoid
        z = torch.sigmoid(z_raw) * self.z_range + self.z_min

        return r, cos_phi, sin_phi, z

class CartesianOutputHead(torch.nn.Module):
    def __init__(self, penultimate_dim, xy_min=-4.27,xy_max=4.27, z_min=-3.374, z_max=2.75,padding=0.15):
        super().__init__()
        z_range = z_max - z_min
        self.z_min = z_min - padding*z_range
        self.z_max = z_max + padding*z_range
        self.z_range = self.z_max - self.z_min

        xy_range = xy_max - xy_min
        self.xy_min = xy_min - padding*xy_range
        self.xy_max = xy_max + padding*xy_range
        self.xy_range = self.xy_max - self.xy_min

        # 3 raw outputs: x, y, z
        self.linear = torch.nn.Linear(penultimate_dim, 3)

    def forward(self, x):
        x_raw, y_raw, z_raw = self.linear(x).unbind(dim=-1)
        
        # x: constrained to [min, max] -> scaled sigmoid
        x = torch.sigmoid(x_raw) * self.xy_range + self.xy_min
        y = torch.sigmoid(y_raw) * self.xy_range + self.xy_min
        z = torch.sigmoid(z_raw) * self.z_range + self.z_min

        return x, y, z

class CylindricalReducedOutputHead(torch.nn.Module):
    def __init__(self, penultimate_dim, z_min=-3.374, z_max=2.75,padding=0.15):
        super().__init__()
        z_range = z_max - z_min
        self.z_min = z_min - padding*z_range
        self.z_max = z_max + padding*z_range
        self.z_range = self.z_max - self.z_min

        # 2 raw outputs: r_raw, z_raw
        self.linear = torch.nn.Linear(penultimate_dim, 2)

    def forward(self, x):
        r_raw, z_raw = self.linear(x).unbind(dim=-1)
        
        # r: must be >= 0, unbounded above
        r = torch.nn.functional.softplus(r_raw)
        # z: constrained to [z_min, z_max] -> scaled sigmoid
        z = torch.sigmoid(z_raw) * self.z_range + self.z_min

        return r, z
