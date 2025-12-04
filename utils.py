import logging
import random
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn import manifold


def get_logger():
    """Get logging."""
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s: - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger


def set_seed(seed_num):
    random.seed(seed_num)
    np.random.seed(seed_num)
    torch.manual_seed(seed_num)
    torch.random.manual_seed(seed_num)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_num)
        torch.backends.cudnn.deterministic = True


def normalize(x):
    """Normalize"""
    x = (x - np.min(x)) / (np.max(x) - np.min(x))
    return x


def normalize_row(x):
    x = (x-np.tile(np.min(x, axis=0), (x.shape[0], 1))) / np.tile((np.max(x, axis=0)-np.min(x, axis=0)), (x.shape[0], 1))
    return x


def euclidean_dist(x, y, root=True):
    """
    Args:
        x: pytorch Variable, with shape [m, d]
        y: pytorch Variable, with shape [n, d]
        root:
    Returns:
        dist: pytorch Variable, with shape [m, n]
    """

    m, n = x.size(0), y.size(0)

    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy

    dist.addmm_(1, -2, x, y.t())
    if root:
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
    return dist


def contrastive_k(features, k, cut_eye=True, is_feature=True):
    if is_feature:
        matrix = euclidean_dist(features, features)
    else:
        matrix = features

    matrix = matrix - torch.diag_embed(torch.diag(matrix))

    tail_k = knn(matrix, k)
    top_k = knn(1 / matrix, k + 1)      # 0也算最小值 +1 后面就不需要给对角线+1

    ret = torch.zeros_like(top_k)
    ret[top_k > 0] = 1
    ret[tail_k > 0] = -1

    if cut_eye:
        ret = ret - torch.eye(ret.shape[0]).cuda()     # 对角线外部单独处理

    return ret


def knn(matrix, k=10, largest=True):
    # 取出每一行前k个最大值的索引
    _, indices = torch.topk(matrix, k=k, dim=1, largest=largest, sorted=True)

    # 将其他元素置零
    mask = torch.zeros_like(matrix)
    mask.scatter_(1, indices, 1)
    # matrix *= mask
    # matrix = matrix - torch.diag(torch.diag(matrix))
    # m1 = matrix.cpu().numpy()
    # 返回保留前k个元素后的矩阵
    return mask


# def eval_aligned_detail(P_gt, P_v1, P_pred_v1, index_mis_aligned, label):
#     label = label - np.min(label)
#     # 1、看求得的转换矩阵和真实的对齐数量
#     num_acc = P_gt.shape[0] - np.sum(np.abs(P_gt - P_pred_v1)) / 2
#     # 2、看和真实的P为同一个类的数目
#     idx_gt = (P_gt @ index_mis_aligned).astype(int)
#     idx_pred = (P_pred_v1 @ index_mis_aligned).astype(int)
#     num_class_acc = (label[idx_gt] == label[idx_pred]).astype(np.int).sum()
#     k = len(np.unique(label))
#     mean, var = eval_acc(P_v1, label[index_mis_aligned], label[idx_gt], k)
#     print('num_acc = %d / %d, num_class_acc = %d / %d, 均值: %.4f, 方差: %.4f' % (num_acc, P_gt.shape[0], num_class_acc, P_gt.shape[0], mean, var))
#
#
# def eval_acc(P, shuffle_label, classes, k):
#     n = P.shape[0]
#     total = np.sum(P, axis=1)
#     mask = np.zeros((n, k))
#     for i in range(k):
#         row = shuffle_label == i
#         mask[row, i] = 1
#
#     one_hot_gt = np.zeros((n, k))
#     one_hot_gt[range(classes.shape[0]), classes] = 1
#     w = np.sum((P @ mask) * one_hot_gt, axis=1)
#     result = w / total
#     mean = np.mean(result)
#     var = np.var(result)
#     return mean, var


def construct_category_matrix(label):
    num_samples = label.shape[0]

    category_matrix = np.zeros((num_samples, num_samples))
    for i in range(num_samples):
        for j in range(num_samples):
            category_matrix[i][j] = (label[i] == label[j])

    return category_matrix


def plot_embedding_2d(data, labels):
    # 标签到颜色的映射
    color_map = {1: 'b', 2: 'c', 3: 'olive', 4: 'peru', 5: 'm',
                 6: 'coral', 7: 'darkgreen', 8: 'deeppink', 9: 'lavender', 10: 'lime',
                 11: 'maroon', 12: 'sienna', 13: 'steelblue', 14: 'yellowgreen', 15: 'whitesmoke',
                 16: 'aliceblue', 17: 'aquamarine', 18: 'gold', 19: 'cadetblue', 20: 'cornflowerblue'}

    # 绘制散点图
    for i in range(len(data)):
        x, y = data[i]
        label = labels[i]
        plt.scatter(x, y, c=color_map.get(label, 'black'))

    # 添加图例
    # plt.legend()
    plt.show()


def plot_tsne(x, labels, plot=True):
    print("Computing t-SNE embedding")
    tsne = manifold.TSNE(n_components=2, init='pca', random_state=0)
    x_tsne = tsne.fit_transform(x)

    if plot:
        plot_embedding_2d(x_tsne, labels)

    return x_tsne
