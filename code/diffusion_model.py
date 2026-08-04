import torch
import torch.nn as nn
import math
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ======================== 1. 时间步嵌入 ========================
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# ======================== 2. 注入时间步的 网络结构 ========================
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
    
    def forward(self, x, t):
        # 普通卷积处理
        h = self.bn1(self.relu(self.conv1(x)))
        # 注入时间步特征 (利用全连接层映射到输出通道数并相加)
        time_emb = self.time_mlp(t)
        time_emb = time_emb.unsqueeze(-1).unsqueeze(-1)
        return h + time_emb

class SimpleUNet(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64, time_emb_dim=128):
        super().__init__()
        # 时间步 embedding 模块
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        self.enc1 = Block(input_dim, hidden_dim, time_emb_dim)
        self.enc2 = Block(hidden_dim, hidden_dim, time_emb_dim)
        
        self.dec1 = Block(hidden_dim * 2, hidden_dim, time_emb_dim)
        self.dec2 = Block(hidden_dim * 2, hidden_dim, time_emb_dim)
        
        self.final = nn.Conv2d(hidden_dim, input_dim, 1)

    def forward(self, x, t):
        t = self.time_mlp(t)
        
        # 编码
        e1 = self.enc1(x, t)
        e2 = self.enc2(e1, t)
        
        # 解码（带跳跃连接）
        # 这里为了简化，将自身与需要连接的 e 层进行 cat
        d1 = self.dec1(torch.cat([e2, e2], dim=1), t)
        d2 = self.dec2(torch.cat([d1, e1], dim=1), t)
        
        return self.final(d2)

# ======================== 3. 前向加噪机制 (Diffusion Process) ========================
def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

timesteps = 200 # 总时间步 T
betas = linear_beta_schedule(timesteps)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)

# 预先计算加噪用的平分项: sqrt(alphas_cumprod) 和 sqrt(1 - alphas_cumprod)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

def q_sample(x_start, t, noise=None):
    """ 
    前向加噪过程：输入原图 x_start 和时间 t，直接用公式计算出带噪图像 x_t，无需一步步循环。
    公式: x_t = sqrt(alphas_cumprod[t]) * x_0 + sqrt(1 - alphas_cumprod[t]) * noise
    """
    if noise is None:
        noise = torch.randn_like(x_start)
    
    # 提取对应时间 t 的系数，并对齐维度 (batch_size, 1, 1, 1)
    sqrt_alphas_cumprod_t = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1).to(x_start.device)
    sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1).to(x_start.device)
    
    return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

# ======================== 4. 模型训练 ========================
model = SimpleUNet(input_dim=3, hidden_dim=64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True) # 加大了批次大小提升速度

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 10
for epoch in range(num_epochs):
    for i, (images, _) in enumerate(dataloader):
        images = images.to(device)
        batch_size = images.shape[0]
        
        # 1. 为这个 Batch 的每张图片随机采样一个时间步 t (范围: [0, timesteps))
        t = torch.randint(0, timesteps, (batch_size,), device=device).long()
        
        # 2. 采样符合标准正态分布的高斯噪声
        noise = torch.randn_like(images)
        
        # 3. 前向加噪：获取加噪后的图像 x_noisy
        x_noisy = q_sample(images, t, noise)
        
        # 4. 反向去噪：让网络看加噪图像和时间 t，让它去猜测当前加上的噪声是什么
        noise_pred = model(x_noisy, t)
        
        # 5. 计算损失：比较网络预测出的噪声 和 我们实际加进去的噪声
        loss = criterion(noise_pred, noise)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"Epoch [{epoch}/{num_epochs}], Step [{i}], Loss: {loss.item():.4f}")
