# %% import libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torchvision.utils as vutils

# %% Load Dataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

IMAGE_SIZE = (128, 128)
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

dataroot = 'D:\datasets\generative-dog-images/all-dogs'
BATCH_SIZE = 128
NUM_WORKERS = 4

dataset = ImageFolder(root=dataroot, transform=transform)
dataloader = DataLoader(dataset, BATCH_SIZE, shuffle=True, pin_memory=True)

dataiter = iter(dataloader)
images, labels = next(dataiter)

images_denorm = images * 0.5 + 0.5
image = np.transpose(vutils.make_grid(images_denorm[:4], 4),(1, 2, 0))
plt.imshow(image)
plt.show()

# %% Generator
NGF = 64
NC = 3
class Generator(nn.Module):
    def  __init__(self, z_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            #ConvTranspose Çıkış = (Girdi - 1) * stride - 2*padding + kernel

            #z_dim ->(batch, 100, 1, 1) -> input = 1
            nn.ConvTranspose2d(z_dim, NGF * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(NGF * 16),
            nn.ReLU(True),
            #output -> (1 - 1) * 1 - 2 * 0 + 4 = 4, Durum boyutu ->(NGF*16, 4, 4)
            
            ##input=( NGF * 16, 4, 4)
            nn.ConvTranspose2d(NGF * 16, NGF * 8, 4, 2, 1, bias=False),
            #output -> (4 - 1) * 2 - 2 * 1 + 4 = 8, Durum boyutu ->(NGF*8, 8, 8)
            
            nn.BatchNorm2d(NGF * 8),
            nn.ReLU(True),

            #input = (NGF*8, 8, 8)
            nn.ConvTranspose2d(NGF * 8, NGF * 4, 4, 2, 1, bias=False),
            #output -> (8 - 1) * 2 - 2 * 1 + 4 = 16, Durum boyutu ->(NGF*4, 16, 16)
           
            nn.BatchNorm2d( NGF * 4),
            nn.ReLU(True),

             #input=( NGF * 4, 16, 16)
            nn.ConvTranspose2d(NGF * 4, NGF * 2, 4, 2, 1, bias=False),
            #output ->(16 - 1) * 2 - 2 * 1 + 4 = 32, Durum boyutu ->(NGF * 2, 32, 32)
            
            nn.BatchNorm2d(NGF * 2),
            nn.ReLU(True),

            #input = (NGF * 2, 32, 32)
            nn.ConvTranspose2d(NGF * 2, NGF, 4, 2, 1, bias=False),
            #output -> (32 - 1) * 2 - 2 * 1 + 4 = 64, Durum boyutu -> (NGF, 64, 64)
            
            nn.BatchNorm2d(NGF),
            nn.ReLU(True),

            #input = (NGF, 64, 64)
            nn.ConvTranspose2d(NGF, NC, 4, 2, 1, bias=False),
            #output -> (64 - 1) * 2 - 2 * 1 + 4 = 128, Cikti boyutu -> (NC, 128, 128)
            
            nn.Tanh()
        )
        
    def forward(self,  z):
       return self.model(z)

z_dim = 100
model_g = Generator(z_dim).to(device)

# %% Discriminator

##Convolution Çıkış = (Girdi + 2*padding - kernel_size) / stride  + 1

NDF = 64
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(

            #input -> NC*128*128
            nn.Conv2d(NC, NDF // 2, 4, 2, 1),
            #output ->(128 + 2 * 1 - 4) / 2 + 1 = 64, Durum boyutu  -> NDF*64*64
            
            nn.BatchNorm2d(NDF // 2),
            nn.LeakyReLU(0.2, inplace=True),

            #input -> NC*64*64
            nn.Conv2d(32, NDF, 4, 2, 1),
            #output ->(64 + 2 * 1 - 4) / 2 + 1 = 32, Durum boyutu  -> NDF*32*32
            
            nn.BatchNorm2d(NDF),
            nn.LeakyReLU(0.2, inplace=True),

            #input = 32*32
            nn.Conv2d(64, NDF * 2, 4, 2, 1),
            #output -> (32 + 2 * 1 - 4) / 2 + 1 = 16, Durum boyutu  -> (NDF*2)*16*16

            nn.BatchNorm2d(NDF * 2),
            nn.LeakyReLU(0.2, inplace=True),

            #input = 16*16
            nn.Conv2d(128, NDF * 4, 4, 2, 1),
            #output -> (16 + 2 * 1 - 4) / 2 + 1 = 8, Durum boyutu  -> (NDF*4)*8*8

            nn.BatchNorm2d(NDF * 4),
            nn.LeakyReLU(0.2, inplace=True),

            #input = 8*8
            nn.Conv2d(256, NDF * 8, 4, 2, 1),
            #output -> (8 + 2 * 1 - 4) / 2 + 1 = 4, Durum boyutu  -> (NDF*8)*4*4
            
            nn.BatchNorm2d(NDF * 8),
            nn.LeakyReLU(0.2, inplace=True),

            #input = 4*4
            nn.Conv2d(512, 1, 4, 1, 0),
            #output -> (4 + 2 * 0 - 4) / 1 + 1 = 1, Durum boyutu  -> 1*1*1 -> evet veya hayir olasiligi

            nn.Sigmoid()
        )

    def forward(self, x):
        return self.main(x)
    
model_d = Discriminator().to(device)

# %% initialize weights

def weights_init(m):
    class_name = m.__class__.__name__

    if class_name.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)

    elif class_name.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

model_g.apply(weights_init)
model_d.apply(weights_init)

criterion = nn.BCELoss()

#DCGAN makalesinin onerisi
LR_g = 0.0002
LR_d = 0.0001
BETA1 = 0.5 

optimizer_d = optim.Adam(model_d.parameters(), lr=LR_d, betas=(BETA1, 0.999))
optimizer_g = optim.Adam(model_g.parameters(), lr=LR_g, betas=(BETA1, 0.999))

print(next(model_g.parameters()).device)
print(next(model_d.parameters()).device)

# %% 
epochs = 75
model_g.train()
model_d.train()
for epoch in range(epochs):
    
    for i, (real_imgs, _) in enumerate(dataloader):
        model_d.zero_grad()
        real_imgs = real_imgs.to(device)
        b_size = real_imgs.size(0)
        label = torch.full((b_size,), 0.9, dtype=torch.float, device=device)
        output = model_d(real_imgs).view(-1)

        loss_d_real = criterion(output, label)
        loss_d_real.backward()
        d_real_acc = output.mean().item()
       
        noise = torch.randn(b_size, z_dim, 1, 1, device=device)
        fake = model_g(noise)

        label.fill_(0.)

        output = model_d(fake.detach()).view(-1)
        loss_d_fake = criterion(output, label)
        loss_d_fake.backward()
        loss_d = loss_d_fake.item() + loss_d_real.item()
        optimizer_d.step()
        d_fake_acc = 1 - output.mean().item()

        model_g.zero_grad()
        label.fill_(1.)

        output = model_d(fake).view(-1)

        loss_g = criterion(output, label)
        loss_g.backward()
        optimizer_g.step()
        g_acc = output.mean().item()

        if i % 100 == 0:
            print(f'Epoch:{epoch + 1}')
            print(f' Discriminator Loss: {loss_d:.4f}')
            print(f'Generator Loss: {loss_g.item():.4f}')
            print(f'Generator succesfull: {g_acc}')
            print(f'Discriminator real image succesfull: {d_real_acc}')
            print(f'Discriminator fake image succesfull: {d_fake_acc}')

        if (epoch + 1) % 3 == 0 and i == 0:
            model_g.eval() 

            with torch.no_grad():
                fixed_noise = torch.randn(10, z_dim, 1, 1, device=device)
                fake_images = model_g(fixed_noise).detach().cpu() 

            grid_img = vutils.make_grid(fake_images, padding=2, normalize=True)

            plt.figure(figsize=(10, 10))
            plt.axis('off')
            plt.title('Eğitim Sonrası Üretilen Köpek Resimleri')

            plt.imshow(np.transpose(grid_img.numpy(), (1, 2, 0)))
            plt.show()
            model_g.train()

# %% save models

torch.save(model_g.state_dict(), 'generator_final.pth')
torch.save(model_d.state_dict(), 'discriminator_final.pth')

print('modeller kaydedildi')

# %% visualization 

model_g.eval() 

with torch.no_grad():
    fixed_noise = torch.randn(4, z_dim, 1, 1, device=device)
    fake_images = model_g(fixed_noise).detach().cpu() 

grid_img = vutils.make_grid(fake_images, padding=2, normalize=True)

plt.figure(figsize=(10, 10))
plt.axis('off')
plt.title('Eğitim Sonrası Üretilen Köpek Resimleri')

plt.imshow(np.transpose(grid_img.numpy(), (1, 2, 0)))
plt.show()