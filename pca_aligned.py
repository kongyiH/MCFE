import torch
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment
import scipy.io as sio
import numpy as np

from configure import get_default_config
from runmodule import RunModule
from utils import euclidean_dist, plot_tsne

dataset = 'Caltech101-20'
config = get_default_config(dataset)
config['Dataset']["name"] = dataset
aligned_rate = config['Dataset']["aligned_ratio"]


run = RunModule(config, 'cuda')
x1 = run.x1.detach().cpu()
x2 = run.x2.detach().cpu()
aligned = torch.from_numpy(run.aligned)
y = run.y_list[0]

plot_tsne(x1.numpy(), y, True)
plot_tsne(x2.numpy(), y, True)
plot_tsne(np.concatenate([x1.numpy(), x2.numpy()], axis=1), y, True)

# cut data
x1_aligned = x1[aligned.bool()]
x2_aligned = x2[aligned.bool()]
x1_unaligned = x1[(1 - aligned).bool()]
x2_unaligned = x2[(1 - aligned).bool()]
x1_aligned = x1_aligned.numpy()
x2_aligned = x2_aligned.numpy()
x1_unaligned = x1_unaligned.numpy()
x2_unaligned = x2_unaligned.numpy()

# dim reduction
n_components = config['Autoencoder']['arch1'][-1]
pca = PCA(n_components=n_components)
z1 = pca.fit_transform(x1.numpy())
z2 = pca.fit_transform(x2.numpy())

# partion
z11 = torch.from_numpy(z1)
z21 = torch.from_numpy(z2)
z1_aligned = z11[aligned.bool()]
z2_aligned = z21[aligned.bool()]
z1_unaligned = z11[(1 - aligned).bool()]
z2_unaligned = z21[(1 - aligned).bool()]
z1_aligned = z1_aligned.numpy()
z2_aligned = z2_aligned.numpy()
z1_unaligned = z1_unaligned.numpy()
z2_unaligned = z2_unaligned.numpy()

# for same dim
save_dict = {
    'x1': z1,
    'x2': z2,
    'y': y
}
# sio.savemat(dataset + '_dim' + str(aligned_rate) + '.mat', save_dict)

# realigned y
y_aligned = y[aligned.bool()]
y_unaligned = y[(1-aligned).bool()]
y_realigned = np.concatenate([y_aligned, y_unaligned], axis=0)

# same dim and realigned
row_indices, col_indices = linear_sum_assignment(euclidean_dist(torch.from_numpy(z1_unaligned), torch.from_numpy(z2_unaligned)).numpy())
z2_realigned = z2_unaligned[col_indices]
z1_re_all = np.concatenate([z1_aligned, z1_unaligned], axis=0)
z2_re_all = np.concatenate([z2_aligned, z2_realigned], axis=0)
save_dict = {
    'x1': z1_re_all,
    'x2': z2_re_all,
    'y': y_realigned
}
# sio.savemat(dataset + '_dim_re' + str(aligned_rate) + '.mat', save_dict)

# align
# row_indices, col_indices = linear_sum_assignment(euclidean_dist(torch.from_numpy(z1), torch.from_numpy(z2)).numpy())
x2_realigned = x2_unaligned[col_indices]
x1_re_all = np.concatenate([x1_aligned, x1_unaligned], axis=0)
x2_re_all = np.concatenate([x2_aligned, x2_realigned], axis=0)
save_dict = {
    'x1': x1.numpy(),
    'x2': x2_re_all,
    'y': y_realigned
}
# sio.savemat(dataset + '_re' + str(aligned_rate) + '.mat', save_dict)

# plot_tsne(np.concatenate([x1.numpy(), x2_re_all], axis=1), y_realigned, True)

print(row_indices, col_indices)
