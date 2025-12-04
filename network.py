import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import euclidean_dist


class Autoencoder(nn.Module):
    """AutoEncoder module that projects features to latent space."""

    def __init__(self, encoder_dim, activation='relu', batchnorm=True, softmax=True):
        """Constructor.

        Args:
          encoder_dim: Should be a list of ints, hidden sizes of
            encoder network, the last element is the size of the latent representation.
          activation: Including "sigmoid", "tanh", "relu", "leakyrelu". We recommend to
            simply choose relu.
          batchnorm: if provided should be a bool type. It provided whether to use the
            batchnorm in autoencoders.
        """
        super(Autoencoder, self).__init__()

        self._dim = len(encoder_dim) - 1
        self._activation = activation
        self._batchnorm = batchnorm
        self._softmax = softmax

        encoder_layers = []
        for i in range(self._dim):
            encoder_layers.append(nn.Linear(encoder_dim[i], encoder_dim[i + 1]))

            if i < self._dim - 1:
                if self._batchnorm:
                    encoder_layers.append(nn.BatchNorm1d(encoder_dim[i + 1]))

                if self._activation == 'sigmoid':
                    encoder_layers.append(nn.Sigmoid())
                elif self._activation == 'leakyrelu':
                    encoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
                elif self._activation == 'tanh':
                    encoder_layers.append(nn.Tanh())
                elif self._activation == 'relu':
                    encoder_layers.append(nn.ReLU())
                else:
                    raise ValueError('Unknown activation type %s' % self._activation)

        if self._softmax:
            encoder_layers.append(nn.Softmax(dim=1))
        self._encoder = nn.Sequential(*encoder_layers)

        decoder_dim = [i for i in reversed(encoder_dim)]
        decoder_layers = []
        for i in range(self._dim):
            decoder_layers.append(
                nn.Linear(decoder_dim[i], decoder_dim[i + 1]))
            if self._batchnorm:
                decoder_layers.append(nn.BatchNorm1d(decoder_dim[i + 1]))
            if self._activation == 'sigmoid':
                decoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                decoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
            elif self._activation == 'tanh':
                decoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                decoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        self._decoder = nn.Sequential(*decoder_layers)

    def encoder(self, x):
        """Encode sample features.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [n_nodes, latent_dim] float tensor, representation Z.
        """
        latent = self._encoder(x)
        return latent

    def decoder(self, latent):
        """Decode sample features.

            Args:
              latent: [num, latent_dim] float tensor, representation Z.

            Returns:
              x_hat: [n_nodes, feat_dim] float tensor, reconstruction x.
        """
        x_hat = self._decoder(latent)
        return x_hat

    def forward(self, x):
        """Pass through autoencoder.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [num, latent_dim] float tensor, representation Z.
              x_hat:  [num, feat_dim] float tensor, reconstruction x.
        """
        latent = self.encoder(x)
        x_hat = self.decoder(latent)
        return x_hat, latent


class SelfExpression(nn.Module):
    def __init__(self, n):
        super(SelfExpression, self).__init__()
        self.Coefficient = nn.Parameter(1e-8 * torch.ones(n, n, dtype=torch.float32), requires_grad=True)

    def forward(self, x):  # shape=[n, d]
        y = torch.matmul(self.Coefficient, x)
        return y


class DualExpression(nn.Module):
    def __init__(self, m, n):
        super(DualExpression, self).__init__()
        self.Coefficient = nn.Parameter(1e-8 * torch.ones(m, n, dtype=torch.float32), requires_grad=True)

    def forward(self, x):  # shape=[n, d]
        y = torch.matmul(self.Coefficient, x)
        return y


class Framework:
    def __init__(self, config):
        """Constructor.

                Args:
                  config: parameters defined in configure.py.
                """
        self._config = config

        if self._config['Autoencoder']['arch1'][-1] != self._config['Autoencoder']['arch2'][-1]:
            raise ValueError('Inconsistent latent dim!')

        self._latent_dim = config['Autoencoder']['arch1'][-1]
        self._num_sample = config['Dataset']['num_sample']
        self._num_classes = config['Dataset']['num_classes']

        # View-specific autoencoders
        self.autoencoder1 = Autoencoder(config['Autoencoder']['arch1'], config['Autoencoder']['activations1'],
                                        config['Autoencoder']['batchnorm'], config['Autoencoder']['softmax'])
        self.autoencoder2 = Autoencoder(config['Autoencoder']['arch2'], config['Autoencoder']['activations2'],
                                        config['Autoencoder']['batchnorm'], config['Autoencoder']['softmax'])

        aligned_num = int(self._num_sample * config['Dataset']["aligned_ratio"])
        self.target_p = SelfExpression(self._num_sample - aligned_num)
        # show framework
        # self.print_framework()

    def print_framework(self):
        print("view 1 autoencoder")
        print(self.autoencoder1)
        print("view 2 autoencoder")
        print(self.autoencoder2)
        print("permutation module")
        print(self.target_p)

    def to_device(self, device):
        """ to cuda if gpu is used """
        self.autoencoder1.to(device)
        self.autoencoder2.to(device)
        self.target_p.to(device)

    def set_train(self):
        self.autoencoder1.train()
        self.autoencoder2.train()
        self.target_p.train()

    def set_eval(self):
        self.autoencoder1.eval()
        self.autoencoder2.eval()
        self.target_p.eval()

    def run_autoencoder(self, x1, x2):
        """ run autoencoder for each view """
        x1_hat, z1 = self.autoencoder1(x1)
        x2_hat, z2 = self.autoencoder2(x2)

        return x1_hat, z1, x2_hat, z2

    def run_permute(self, z1, z2, lambda4):
        z1_hat = self.target_p(z1)
        loss_se = F.mse_loss(z1_hat, z2, reduction='sum')
        loss_coe = torch.sum(torch.pow(self.target_p.Coefficient, 2))

        # print(loss_se.item())
        # print(loss_coe.item())
        return loss_se + lambda4 * loss_coe

    def get_p(self):
        return self.target_p.Coefficient

    def save_model(self, model_path, with_p=False):
        save_dict = {'ae1': self.autoencoder1.state_dict(),
                     'ae2': self.autoencoder2.state_dict()
                     }

        if with_p:
            save_dict['p'] = self.target_p.state_dict()

        torch.save(save_dict, model_path)

        print("save model success!")

    def load_model(self, model_path, with_p=False):
        model_dict = torch.load(model_path)
        self.autoencoder1.load_state_dict(model_dict['ae1'])
        self.autoencoder2.load_state_dict(model_dict['ae2'])

        if with_p:
            self.target_p.load_state_dict(model_dict['p'])

        print("load model success!")


def reconstruct_loss(inputs_list, ae_decoded_list):
    return nn.MSELoss()(inputs_list[0], ae_decoded_list[0]), nn.MSELoss()(inputs_list[1], ae_decoded_list[1])


# def contrastive_loss(z1, z2, graph1, graph2, aligned, furthest=9):
#     dis = euclidean_dist(z1, z2)
#
#     # neg pair
#     pos = (dis * (graph2 > 0) + dis.t() * (graph1 > 0))[aligned.bool()]
#
#     # pos pair
#     dis = dis - furthest
#     neg = (graph2 * (graph2 < 0) * (dis < 0) * dis + graph1 * (graph1 < 0) * (dis.t() < 0) * dis.t())[aligned.bool()]
#
#     return torch.mean(pos + neg)


def contrastive_loss(z1, z2, graph1, graph2, aligned, furthest=9):
    dis = euclidean_dist(z1, z2)

    # import numpy as np
    # print(np.max(dis.detach().cpu().numpy()))

    # pos pair
    pos1 = (dis * (graph2 > 0))[aligned.bool()]
    pos2 = (dis.t() * (graph1 > 0))[aligned.bool()]

    # neg pair
    neg1 = ((graph2 < 0) * torch.pow(torch.clamp(furthest - dis, min=0.0), 2))[aligned.bool()]
    neg2 = ((graph1 < 0) * torch.pow(torch.clamp(furthest - dis.t(), min=0.0), 2))[aligned.bool()]

    return torch.mean(pos1) + torch.mean(pos2) + torch.mean(neg1) + torch.mean(neg2)


def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()


def student_t(z, centre, alpha):
    q = 1.0 / (1.0 + torch.sum(
        torch.pow(z.unsqueeze(1) - centre, 2), 2) / alpha)
    q = q.pow((alpha + 1.0) / 2.0)
    return (q.t() / torch.sum(q, 1)).t()
