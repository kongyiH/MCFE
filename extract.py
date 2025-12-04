import cvxpy as cp
import numpy as np
import torch
from cvxpy.atoms.elementwise.power import power
from sklearn.preprocessing import normalize


def norm(X):
    # mm = MinMaxScaler()
    # return mm.fit_transform(X)
    X = np.abs(X)
    X_max = np.max(X, axis=0)
    for i in range(len(X_max)):
        if X_max[i] == 0:
            X_max[i] = 1e-8
    X /= X_max
    return X


def find_sparse_sol(Y, i, N, D, weight):
    if i == 0:
        Ybari = Y[:, 1:N]
    if i == N - 1:
        Ybari = Y[:, 0:N - 1]
    if i != 0 and i != N - 1:
        Ybari = np.concatenate((Y[:, 0:i], Y[:, i + 1:N]), axis=1)
    yi = Y[:, i].reshape(D, 1)

    # this ci will contain the solution of the l1 optimisation problem:
    # min (||yi - Ybari*ci||F)^2 + lambda*||ci||1   st. sum(ci) = 1

    ci = cp.Variable(shape=(N - 1, 1))
    constraint = [cp.sum(ci) == 1]
    # constraint = []
    obj = cp.Minimize(power(cp.norm(yi - Ybari @ ci, 2), 2) + weight * cp.norm(ci, 2))  # lambda = 199101
    prob = cp.Problem(obj, constraint)
    prob.solve(solver='MOSEK')
    return ci.value


def extract_coefficient(X, weight):
    # X: (dim, n_sample)
    dim_sample = X.shape[0]
    num_sample = X.shape[1]
    C = np.concatenate((np.zeros((1, 1)), find_sparse_sol(X, 0, num_sample, dim_sample, weight)), axis=0)
    for i in range(1, num_sample):
        ci = find_sparse_sol(X, i, num_sample, dim_sample, weight)
        zero_element = np.zeros((1, 1))
        cif = np.concatenate((ci[0:i, :], zero_element, ci[i:num_sample, :]), axis=0)
        C = np.concatenate((C, cif), axis=1)
        # print("iterator %d/%d" % (i, num_sample))
    print("Affinity matrix calculation completed!")
    return np.around(C, decimals=4)


def mutual_knn_matrix(similarity_matrix, k=0, largest=True):
    # 取出每一行前k个最大值的索引
    _, indices = torch.topk(similarity_matrix, k=k, dim=1, largest=largest, sorted=True)
    # k近邻矩阵
    mask = torch.zeros_like(similarity_matrix)
    mask.scatter_(1, indices, 1)
    # 互k近邻布尔矩阵
    flag = (mask == 1) & (mask == mask.t())
    a = flag.int().sum(1)
    # 将其他元素置零
    similarity_matrix *= mask
    # similarity_matrix = mask.int()
    m1 = similarity_matrix.cpu().numpy()
    # 返回保留互k近邻矩阵
    return similarity_matrix


def get_self_expression_matrix(fea, weight=10):
    # if not os.path.lexists(coef_path):
    #     coef = extract_coefficient(fea.T, weight=weight)
    #     sio.savemat(coef_path, {'coef': coef})
    # else:
    #     coef = sio.loadmat(coef_path)['coef']
    coef = extract_coefficient(fea.T, weight=weight)
    coef = normalize(np.abs(coef), norm='max', axis=0)
    return coef.astype(np.float32)
