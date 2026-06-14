import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib as plt
import numpy as npy
import torch.nn as nn
import torch.nn.functional as fun
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import tensorflow as tf
import tensorboard as tb
tf.io.gfile = tb.compat.tensorflow_stub.io.gfile

class firstNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 10, 5)
        self.conv2 = nn.Conv2d(10, 10, 5)
        self.mxp = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(10 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.mxp(fun.relu(self.conv1(x)))
        x = self.mxp(fun.relu(self.conv2(x)))
        x = x.view(-1, 10 * 5 * 5)
        x = fun.relu(self.fc1(x))
        x = fun.relu(self.fc2(x))
        x = self.fc3(x)
        return x


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
module = firstNN().to(device)
lossfun = nn.CrossEntropyLoss()
optimizer = optim.SGD(module.parameters(), lr=0.001, momentum=0.9)

trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
training_set = torchvision.datasets.CIFAR10('./data1', train = True, download=True, transform=trans)
testing_set = torchvision.datasets.CIFAR10('./data1', train=False, download=True, transform=trans)
testing_loader = torch.utils.data.DataLoader(testing_set, batch_size=64, shuffle=True, num_workers=0)
training_loader = torch.utils.data.DataLoader(training_set, batch_size=64, shuffle=True, num_workers=0)
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

writer = SummaryWriter('runs/self_exam1')

for epoch in range(2):
    module.train(True)
    tloss = 0.0
    for i, (features, labels) in enumerate(training_loader, 0):
        optimizer.zero_grad()
        features, labels = features.to(device), labels.to(device)

        out = module(features)
        loss = lossfun(out, labels)
        loss.backward()
        optimizer.step()
        tloss += loss.item()
        
        if(i % 100 == 99):
            print('batch: {}'.format(i + 1))
        if(i % 500 == 499):
            module.train(False)
            vtloss = 0.0
            with torch.no_grad():
                for j, (vfeatures, vlabels) in enumerate(testing_loader, 0):
                    vfeatures, vlabels = vfeatures.to(device), vlabels.to(device)
                    vout = module(vfeatures)
                    vloss = lossfun(vout, vlabels)
                    vtloss += vloss.item()
            module.train(True)
            writer.add_scalars('training vs testing loss', {'training loss': tloss / 500, 'testing loss': vtloss / len(testing_loader)}, epoch * len(training_loader) + 1)
            tloss = 0.0
    print('done training')
    writer.flush()