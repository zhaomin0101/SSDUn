from torch import nn
import torch
import torch.nn.functional as F


class EncoderCNN(nn.Module):
    def __init__(self, P, Channel):
        super(EncoderCNN, self).__init__()
        self.P = P
        self.Channel = Channel

        self.conv3 = nn.Conv2d(Channel, 64, (3, 3))
        self.bn3 = nn.BatchNorm2d(64)

        self.conv4 = nn.Conv2d(64, 32, (3, 3))
        self.bn4 = nn.BatchNorm2d(32)

        self.conv5 = nn.Conv2d(32, P, (3, 3))


        self.init_parameters()

    def init_parameters(self):
        for m in self.modules():
            classname = m.__class__.__name__
            if classname.find('Conv') != -1:

                nn.init.kaiming_uniform_(m.weight.data)
                nn.init.constant_(m.bias.data, 0)
            elif classname.find('BatchNorm') != -1:
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)
            elif classname.find('Linear') != -1:
                nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0)

    def encoder_a(self, x):
        x = nn.ReplicationPad2d(padding=(1, 1, 1, 1))(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = nn.ReplicationPad2d(padding=(1, 1, 1, 1))(x)
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = nn.ReplicationPad2d(padding=(1, 1, 1, 1))(x)
        x = self.conv5(x)
        a = F.softmax(x, dim=1)
        return a

    def forward(self, y):
        a = self.encoder_a(y)
        return a


if __name__ == '__main__':
    P, Channel = 4, 198
    model = EncoderCNN(P, Channel)
    input = torch.randn(10, Channel, 8, 8)
    a = model(input)
    print('Shape of abundance maps:', a.shape)
