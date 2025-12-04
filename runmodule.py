import torch
import itertools

import numpy as np
import torch.nn.functional as F
import scipy.io as sio
from sklearn.preprocessing import normalize

import evaluation
import utils
from network import Framework, reconstruct_loss, contrastive_loss, target_distribution, student_t
from datasets import load_data
from utils import contrastive_k, construct_category_matrix


class RunModule:
    def __init__(self, config, device):
        self.cfg = config
        self.device = device
        # self.module = Framework(config)
        self.x_list, self.y_list, self.aligned = load_data(config)
        self.x1 = torch.from_numpy(self.x_list[0]).to(device)
        self.x2 = torch.from_numpy(self.x_list[1]).to(device)

        self.category_matrix = construct_category_matrix(self.y_list[0])

        self.model_path = "./pretrain/" + self.cfg['Dataset']["name"] + str(self.cfg['Dataset']["aligned_ratio"])

    def pretrain_ae(self):
        print("pretrain for ae ...")

        # init graph for each view
        if self.cfg['Dataset']['using_tsne']:
            x1_tsne = utils.plot_tsne(self.x1.detach().cpu().numpy(), self.y_list[0], False)
            x2_tsne = utils.plot_tsne(self.x2.detach().cpu().numpy(), self.y_list[0], False)
            graph1 = contrastive_k(torch.from_numpy(x1_tsne).to(self.device), self.cfg["Dataset"]["knn"])
            graph2 = contrastive_k(torch.from_numpy(x2_tsne).to(self.device), self.cfg["Dataset"]["knn"])
        else:
            graph1 = contrastive_k(self.x1, self.cfg["Dataset"]["knn"])
            graph2 = contrastive_k(self.x2, self.cfg["Dataset"]["knn"])

        module = Framework(self.cfg)

        # get cfg
        device = self.device
        epochs = self.cfg['training']['pre_epoch']
        print_num = self.cfg['print_num']

        lambda1 = self.cfg['training']['lambda1']
        lambda2 = self.cfg['training']['lambda2']
        lambda3 = self.cfg['training']['lambda3']

        start_category_alignment = self.cfg['training']['start_category_alignment']     # training stage
        alpha = self.cfg['training']['alpha']         # param for kl_div
        furthest = self.cfg['training']['furthest']     # param for contrastive

        # set optimizer and train mode
        optimizer = torch.optim.Adam(
            itertools.chain(module.autoencoder1.parameters(), module.autoencoder2.parameters()),
            lr=self.cfg['training']['lr'], weight_decay=self.cfg['training']['weight_decay'])
        module.to_device(self.device)
        module.set_train()

        # start training
        x1 = self.x1
        x2 = self.x2
        I = torch.eye(x1.shape[0]).to(device)
        aligned = torch.from_numpy(self.aligned).to(self.device)
        for epoch in range(epochs):
            # run model
            x1_hat, z1, x2_hat, z2 = module.run_autoencoder(x1, x2)

            # reconstruction loss for each view
            loss_rec1, loss_rec2 = reconstruct_loss([x1, x2], [x1_hat, x2_hat])
            loss = loss_rec1 + loss_rec2

            # onr to one aligned
            loss_aligned = contrastive_loss(z1, z2, I, I, aligned, furthest)
            loss += loss_aligned * lambda1

            # multi-object contrastive loss
            loss_cl = contrastive_loss(z1, z2, graph1, graph2, aligned, furthest)
            loss += loss_cl * lambda3

            # clustering loss
            if epoch >= start_category_alignment:
                z1_q = student_t(z1, centre, alpha)
                z2_q = student_t(z2, centre, alpha)
                loss_clu1 = F.kl_div(z1_q.log(), tar_dis1, reduction="batchmean")
                loss_clu2 = F.kl_div(z2_q.log(), tar_dis2, reduction="batchmean")
                loss += (loss_clu1 + loss_clu2) * lambda2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_prin1 = loss_rec1.item()
            loss_prin2 = loss_rec2.item()
            loss_prin3 = loss_cl.item()

            if (epoch + 1) % print_num == 0:
                output = "Epoch : {:.0f}/{:.0f} ===> Reconstruction loss 1 = {:.4f}===> " \
                         "Reconstruction loss 2 = {:.4f} ===> contrastiveloss = {:.4f}" \
                    .format((epoch + 1), epochs, loss_prin1, loss_prin2, loss_prin3)
                print("\033[2;29m" + output + "\033[0m")

                # # view clustering results
                with torch.no_grad():
                    module.set_eval()

                    _, z1, _, z2 = module.run_autoencoder(self.x1, self.x2)
                    res = evaluation.clustering([np.concatenate([z1.cpu().numpy(), z2.cpu().numpy()], axis=0)],
                                                np.concatenate([self.y_list[0], self.y_list[0]], axis=0))
                    print("\033[2;29m" + '          z1+z2 view_concat ' + str(res['kmeans']) + "\033[0m")

                    centre = torch.from_numpy(res['centre']).to(device)
                    tar_dis1 = target_distribution(student_t(z1, centre, alpha))
                    tar_dis2 = target_distribution(student_t(z2, centre, alpha))

                    # z1 z2 complete results
                    z1z2 = torch.cat([z1, z2], dim=1).cpu().numpy()
                    scores = evaluation.clustering([z1z2], self.y_list[0])['kmeans']
                    print("\033[2;29m" + '          z1z2 view_concat ' + str(scores) + "\033[0m")
                    # scores = evaluation.clustering([z1.cpu().numpy()], self.y_list[0])['kmeans']
                    # logger.info("\033[2;29m" + 'z1 view_concat ' + str(scores) + "\033[0m")
                    # scores = evaluation.clustering([z2.cpu().numpy()], self.y_list[0])['kmeans']
                    # logger.info("\033[2;29m" + 'z2 view_concat ' + str(scores) + "\033[0m")

                    module.set_train()

        # save model
        module.save_model(self.model_path + ".pkl")

    def get_coefficient(self):
        from extract import get_self_expression_matrix

        print("get self-expression matrix from z ...")

        module = Framework(self.cfg)
        module.to_device(self.device)
        module.load_model(self.model_path + ".pkl")
        # get pretrained z
        with torch.no_grad():
            _, z1, _, z2 = module.run_autoencoder(self.x1, self.x2)

        se1 = get_self_expression_matrix(z1.detach().cpu().numpy(), self.cfg['training']['weight_se'])
        se2 = get_self_expression_matrix(z2.detach().cpu().numpy(), self.cfg['training']['weight_se'])

        save_dict = {"coe1": se1, "coe2": se2}
        sio.savemat(self.model_path + ".mat", save_dict)

    def train(self):
        print("start training ...")

        module = Framework(self.cfg)

        # get cfg
        device = self.device
        epochs = self.cfg['training']['epoch']
        knn_exp = self.cfg['training']['knn_exp']
        using_prob = self.cfg['training']['using_prob']
        print_num = self.cfg['print_num']

        # weight param
        lambda1 = self.cfg['training']['lambda1']
        lambda2 = self.cfg['training']['lambda2']
        lambda3 = self.cfg['training']['lambda3']
        lambda4 = self.cfg['training']['lambda4']

        # loss param
        alpha = self.cfg['training']['alpha']  # param for kl_div
        furthest = self.cfg['training']['furthest']  # param for contrastive

        # set optimizer and train mode
        module.load_model(self.model_path + ".pkl")
        optimizer = torch.optim.Adam(itertools.chain(module.autoencoder1.parameters(),
                                                     module.autoencoder2.parameters(),
                                                     module.target_p.parameters()),
                                     lr=self.cfg['training']['lr'])
        module.to_device(self.device)
        module.set_train()

        # x y and aligned infor
        x1 = self.x1
        x2 = self.x2
        aligned = torch.from_numpy(self.aligned).to(self.device)
        category_matrix = self.category_matrix[(1-self.aligned).astype(bool)][:, (1-self.aligned).astype(bool)]
        aligned_y = self.y_list[0][self.aligned.astype(bool)]
        unaligned_y = self.y_list[0][(1-self.aligned).astype(bool)]

        # get pretrained z
        with torch.no_grad():
            _, z1, _, z2 = module.run_autoencoder(x1, x2)

            # plot tsne for view
            # plot_tsne(z1.detach().cpu().numpy(), self.y_list[0])
            # plot_tsne(z2.detach().cpu().numpy(), self.y_list[0])

        # construct target distribute
        res = evaluation.clustering([np.concatenate([z1.cpu().numpy(), z2.cpu().numpy()], axis=0)],
                                    np.concatenate([self.y_list[0], self.y_list[0]], axis=0))
        print("\033[2;29m" + 'start     z1+z2 view_concat ' + str(res['kmeans']) + "\033[0m")
        centre = torch.from_numpy(res['centre']).to(device)
        tar_dis1 = target_distribution(student_t(z1, centre, alpha))
        tar_dis2 = target_distribution(student_t(z2, centre, alpha))

        # get coefficient matrix
        se_matrix = sio.loadmat(self.model_path + ".mat")
        se1 = torch.from_numpy(se_matrix["coe1"]).to(device)
        se2 = torch.from_numpy(se_matrix["coe2"]).to(device)
        # use aligned data as anchor
        se1 = se1[:, aligned.bool()]
        se2 = se2[:, aligned.bool()]
        se1_n = normalize(np.abs(se1.detach().cpu().numpy()), norm='max', axis=0)
        se2_n = normalize(np.abs(se2.detach().cpu().numpy()), norm='max', axis=0)
        z1_up = torch.cat([z1, torch.from_numpy(se1_n).to(device)], dim=1)
        z2_up = torch.cat([z2, torch.from_numpy(se2_n).to(device)], dim=1)
        # z1_up = z1
        # z2_up = z2

        # import seaborn as sns
        # import matplotlib.pyplot as plt
        #
        # sns.heatmap(se1)
        # plt.show()

        # init graph for each view
        graph1 = contrastive_k(z1_up, self.cfg["Dataset"]["knn"])
        graph2 = contrastive_k(z2_up, self.cfg["Dataset"]["knn"])
        I = torch.eye(x1.shape[0]).to(device)
        for epoch in range(epochs):
            # run model
            x1_hat, z1, x2_hat, z2 = module.run_autoencoder(x1, x2)
            loss_se = module.run_permute(z1_up[(1-aligned).bool()], z2_up[(1-aligned).bool()], lambda4)

            # reconstruction loss for each view
            loss_rec1, loss_rec2 = reconstruct_loss([x1, x2], [x1_hat, x2_hat])
            loss = loss_rec1 + loss_rec2

            # onr to one aligned
            loss_aligned = contrastive_loss(z1, z2, I, I, aligned, furthest)
            loss += loss_aligned * lambda1

            # multi-object contrastive loss
            loss_cl = contrastive_loss(z1, z2, graph1, graph2, aligned, furthest)
            loss += loss_cl * lambda3

            # clustering loss
            z1_q = student_t(z1, centre, alpha)
            z2_q = student_t(z2, centre, alpha)
            loss_clu1 = F.kl_div(z1_q.log(), tar_dis1, reduction="batchmean")
            loss_clu2 = F.kl_div(z2_q.log(), tar_dis2, reduction="batchmean")
            loss += (loss_clu1 + loss_clu2) * lambda2

            optimizer.zero_grad()
            loss_se.backward()
            optimizer.step()

            if epoch % 10 == 0:
                with torch.no_grad():
                    module.set_eval()

                    # 对其率评价指标
                    se_matrix = module.get_p().detach().cpu().numpy()
                    instance_aligned, category_aligned, prob_matrix, aligned_matrix = \
                        evaluation.evaluation_p(se_matrix, category_matrix, knn_exp)
                    print("IAR: {}, CAR: {}".format(instance_aligned, category_aligned))

                    # import seaborn as sns
                    # import matplotlib.pyplot as plt
                    #
                    # sns.heatmap(se_matrix)
                    # plt.show()

                    # results for Z1+Z2
                    _, z1, _, z2 = module.run_autoencoder(self.x1, self.x2)
                    res = evaluation.clustering([np.concatenate([z1.cpu().numpy(), z2.cpu().numpy()], axis=0)],
                                                np.concatenate([self.y_list[0], self.y_list[0]], axis=0))
                    print("\033[2;29m" + '          z1+z2 view_concat ' + str(res['kmeans']) + "\033[0m")

                    centre = torch.from_numpy(res['centre']).to(device)
                    tar_dis1 = target_distribution(student_t(z1, centre, alpha))
                    tar_dis2 = target_distribution(student_t(z2, centre, alpha))

                    # aligned part
                    if using_prob:
                        aligned_matrix = torch.from_numpy(prob_matrix).to(device)
                    else:
                        aligned_matrix = torch.from_numpy(aligned_matrix).to(device)        # scene15-aligned_matrix
                    z1z2_aligned = torch.cat([z1[aligned.bool()], z2[aligned.bool()]], dim=1).cpu().numpy()
                    z1z2_unaligned = torch.cat([z1[(1-aligned).bool()],
                                                torch.matmul(aligned_matrix, z2[(1-aligned).bool()])], dim=1).cpu().numpy()
                    scores = evaluation.clustering([np.concatenate([z1z2_aligned, z1z2_unaligned], axis=0)],
                                                   np.concatenate([aligned_y, unaligned_y], axis=0))['kmeans']
                    print("\033[2;29m" + '          z1z2 view_concat ' + str(scores) + "\033[0m")

                    # utils.plot_tsne(np.concatenate([z1z2_aligned, z1z2_unaligned], axis=0), np.concatenate([aligned_y, unaligned_y], axis=0), True)

                    # results for true Z1Z2
                    z1z2 = torch.cat([z1, z2], dim=1).cpu().numpy()
                    scores = evaluation.clustering([z1z2], self.y_list[0])['kmeans']
                    print("\033[2;29m" + 'gt aligned z1z2 view_concat ' + str(scores) + "\033[0m")
                    # scores = evaluation.clustering([z1.cpu().numpy()], self.y_list[0])['kmeans']
                    # logger.info("\033[2;29m" + 'z1 view_concat ' + str(scores) + "\033[0m")
                    # scores = evaluation.clustering([z2.cpu().numpy()], self.y_list[0])['kmeans']
                    # logger.info("\033[2;29m" + 'z2 view_concat ' + str(scores) + "\033[0m")

                    # get P
                    coe = module.get_p().detach().cpu().numpy()
                    save_dict = {'our': coe}

                    from scipy.optimize import linear_sum_assignment
                    from utils import euclidean_dist

                    z1_un = z1_up[(1 - aligned).bool()]
                    z2_un = z2_up[(1 - aligned).bool()]
                    row_indices, col_indices = linear_sum_assignment(
                        euclidean_dist(z1_un, z2_un).detach().cpu().numpy())
                    P_hun = np.zeros((row_indices.shape[0], row_indices.shape[0]))
                    for i in range(row_indices.shape[0]):
                        P_hun[row_indices[i]][col_indices[i]] = 1
                    instance_aligned, category_aligned, prob_matrix, aligned_matrix = \
                        evaluation.evaluation_p(P_hun, category_matrix, 1)
                    # print("hun IAR: {}, CAR: {}".format(instance_aligned, category_aligned))

                    save_dict['hung'] = P_hun

                    from alignment import alignment
                    P_pre = alignment(euclidean_dist(z1_un, z2_un)).detach().cpu().numpy()
                    instance_aligned, category_aligned, prob_matrix, aligned_matrix = \
                        evaluation.evaluation_p(P_pre, category_matrix, 1)
                    # print("PVC IAR: {}, CAR: {}".format(instance_aligned, category_aligned))

                    save_dict['PVC'] = P_pre

                    save_dict['y'] = unaligned_y
                    # sio.savemat(self.cfg['Dataset']["name"] + '_P_' + str(epoch), save_dict)

                    module.set_train()

    def test_Hand(self):
        print("start training ...")

        module = Framework(self.cfg)

        # get cfg
        device = self.device

        # loss param
        alpha = self.cfg['training']['alpha']  # param for kl_div

        # set optimizer and train mode
        module.load_model(self.model_path + ".pkl")
        module.to_device(self.device)
        module.set_eval()

        # x y and aligned infor
        x1 = self.x1
        x2 = self.x2
        aligned = torch.from_numpy(self.aligned).to(self.device)

        # get pretrained z
        with torch.no_grad():
            _, z1, _, z2 = module.run_autoencoder(x1, x2)

        # get coefficient matrix
        se_matrix = sio.loadmat(self.model_path + ".mat")
        se1 = torch.from_numpy(se_matrix["coe1"]).to(device)
        se2 = torch.from_numpy(se_matrix["coe2"]).to(device)
        # use aligned data as anchor
        se1 = se1[:, aligned.bool()]
        se2 = se2[:, aligned.bool()]
        se1_n = normalize(np.abs(se1.detach().cpu().numpy()), norm='max', axis=0)
        se2_n = normalize(np.abs(se2.detach().cpu().numpy()), norm='max', axis=0)
        z1_up = torch.cat([z1, torch.from_numpy(se1_n).to(device)], dim=1)
        z2_up = torch.cat([z2, torch.from_numpy(se2_n).to(device)], dim=1)

        from scipy.optimize import linear_sum_assignment
        from utils import euclidean_dist

        z1_up = z1_up.cpu()
        z2_up = z2_up.cpu()
        row_indices, col_indices = linear_sum_assignment(euclidean_dist(z1_up, z2_up).numpy())
        z1_up = z1_up.numpy()
        z2_up = z2_up.numpy()
        z2_up = z2_up[col_indices]

        res = evaluation.clustering([np.concatenate([z1_up, z2_up], axis=0)],
                                    np.concatenate([self.y_list[0], self.y_list[0]], axis=0))
        print("\033[2;29m" + '          z1+z2 view_concat ' + str(res['kmeans']) + "\033[0m")

    def get_umap(self):
        module = Framework(self.cfg)

        # set optimizer and train mode
        module.load_model(self.model_path + ".pkl")
        module.to_device(self.device)
        module.set_eval()

        utils.plot_tsne(self.x1.detach().cpu().numpy(), self.y_list[0], True)
        utils.plot_tsne(self.x2.detach().cpu().numpy(), self.y_list[0], True)

        # get pretrained z
        with torch.no_grad():
            _, z1, _, z2 = module.run_autoencoder(self.x1, self.x2)

        utils.plot_tsne(z1.detach().cpu().numpy(), self.y_list[0], True)
        utils.plot_tsne(z2.detach().cpu().numpy(), self.y_list[0], True)
