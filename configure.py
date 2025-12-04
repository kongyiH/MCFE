def get_default_config(data_name):
    if data_name in ['Caltech101-20']:
        return dict(
            Autoencoder=dict(
                arch1=[1984, 1024, 1024, 20],  # the last number is the dimension of latent representation
                arch2=[512, 1024, 1024, 20],  # the last number in arch1 and arch2 should be the same
                activations1='relu',
                activations2='relu',
                batchnorm=True,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=2386,
                num_classes=20,
                aligned_ratio=0.5,
                using_tsne=False,
                knn=10,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=1000,
                epoch=300,
                lr=0.001,
                weight_decay=0,

                # loss weight
                lambda1=10,         # for one by one alignment
                lambda2=0.1,        # for kl_div category alignment
                lambda3=10,         # for one to multi alignment
                lambda4=1000,     # for self-expression

                # training stage
                start_category_alignment=500,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=16,

                # param for SSC
                weight_se=0.1,

                # param for alignment
                knn_exp=60,
                using_prob=True
            ),
        )

    elif data_name in ['Scene_15']:
        """The default configs."""
        return dict(
            Autoencoder=dict(
                arch1=[20, 2048, 1024, 1024, 10],
                arch2=[59, 2048, 1024, 1024, 10],
                activations1='relu',
                activations2='relu',
                batchnorm=False,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=4485,
                num_classes=15,
                aligned_ratio=0.5,
                using_tsne=False,
                knn=2,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=3400,
                epoch=500,
                lr=0.001,
                weight_decay=0,

                # loss weight
                lambda1=100,
                lambda2=0.0001,
                lambda3=0.01,
                lambda4=10,

                # training stage
                start_category_alignment=2800,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=0.8,

                # param for SSC
                weight_se=0.001,

                # param for alignment
                knn_exp=150,
                using_prob=True
            ),
        )

    elif data_name in ['HandWritten']:
        """The default configs."""
        return dict(
            Autoencoder=dict(
                arch1=[240, 1024, 1024, 1024, 10],
                arch2=[216, 1024, 1024, 1024, 10],
                activations1='relu',
                activations2='relu',
                batchnorm=False,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=2000,
                num_classes=10,
                aligned_ratio=0.5,
                using_tsne=True,
                knn=10,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=4500,
                epoch=1500,
                lr=1.0e-3,
                weight_decay=0,

                # loss weight
                lambda1=20,
                lambda2=0.0001,
                lambda3=20,
                lambda4=10,       # 2

                # training stage
                start_category_alignment=1200,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=0.2,

                # param for SSC
                weight_se=0.01,

                # param for alignment
                knn_exp=40,
                using_prob=True
            ),
        )

    elif data_name in ['Caltech101_7']:
        """The default configs."""
        return dict(
            Autoencoder=dict(
                arch1=[1984, 1024, 1024, 10],
                arch2=[512, 1024, 1024, 10],
                activations1='relu',
                activations2='relu',
                batchnorm=True,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=1474,
                num_classes=7,
                aligned_ratio=0.5,
                using_tsne=False,
                knn=10,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=2000,
                epoch=500,
                lr=1.0e-4,
                weight_decay=0,

                # loss weight
                lambda1=5,
                lambda2=0.1,
                lambda3=10,
                lambda4=90000,

                # training stage
                start_category_alignment=600,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=16,

                # param for SSC
                weight_se=4500,

                # param for alignment
                knn_exp=100,
                using_prob=True
            ),
        )

    elif data_name in ['WebKB']:
        """The default configs."""
        return dict(
            Autoencoder=dict(
                arch1=[2949, 1024, 1024, 10],
                arch2=[334, 1024, 1024, 10],
                activations1='relu',
                activations2='relu',
                batchnorm=True,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=1051,
                num_classes=2,
                aligned_ratio=0.5,
                using_tsne=True,
                knn=10,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=1000,
                epoch=300,
                lr=0.001,
                weight_decay=0,

                # loss weight
                lambda1=100,
                lambda2=0.05,
                lambda3=0.1,                    # 0.01
                lambda4=10000,

                # training stage
                start_category_alignment=600,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=36,             # 81

                # param for SSC
                weight_se=0.1,

                # param for alignment
                knn_exp=90,
                using_prob=True
            ),

        )

    elif data_name in ['prokaryotic']:
        """The default configs."""
        return dict(
            Autoencoder=dict(
                arch1=[393, 1024, 1024, 10],
                arch2=[438, 1024, 1024, 10],
                activations1='relu',
                activations2='relu',
                batchnorm=False,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=551,
                num_classes=4,
                aligned_ratio=0.5,
                using_tsne=False,
                knn=2,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=2000,
                epoch=200,
                lr=1.0e-3,
                weight_decay=0,

                # loss weight
                lambda1=1,
                lambda2=0.0001,  # 0.01,
                lambda3=0.01,  # 20,
                lambda4=2000,

                # training stage
                start_category_alignment=1500,  # 1000,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=12,

                # param for SSC
                weight_se=1,

                # param for alignment
                knn_exp=240,                # 200 for 0.6   100 for 0.8
                using_prob=True
            ),
        )

    elif data_name in ['Caltech101']:
        return dict(
            Autoencoder=dict(
                arch1=[1984, 1024, 1024, 10],  # the last number is the dimension of latent representation
                arch2=[512, 1024, 1024, 10],  # the last number in arch1 and arch2 should be the same
                activations1='relu',
                activations2='relu',
                batchnorm=True,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=9144,
                num_classes=102,
                aligned_ratio=0.5,
                using_tsne=False,
                knn=2,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=4800,
                epoch=200,
                lr=0.001,
                weight_decay=0,

                # loss weight
                lambda1=100,  # for one by one alignment
                lambda2=0.01,  # 0.1,        # for kl_div category alignment
                lambda3=100,  # 10,         # for one to multi alignment
                lambda4=100,  # 0.0001,         # for self-expression

                # training stage
                start_category_alignment=3000,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=4,

                # param for SSC
                weight_se=0.1,

                # param for alignment
                knn_exp=120,
                using_prob=True
            ),
        )

    elif data_name in ['Reuters_dim10']:
        return dict(
            Autoencoder=dict(
                arch1=[10, 1204, 1024, 1024, 10],  # the last number is the dimension of latent representation
                arch2=[10, 1024, 1024, 1024, 10],  # the last number in arch1 and arch2 should be the same
                activations1='relu',
                activations2='relu',
                batchnorm=False,
                softmax=False,
            ),
            Dataset=dict(
                num_sample=18758,
                num_classes=6,
                aligned_ratio=0.5,
                using_tsne=True,
                knn=5,
            ),
            training=dict(
                seed=123,
                batch_size=256,
                pre_epoch=19000,
                epoch=800,
                lr=0.001,
                weight_decay=0,

                # loss weight
                lambda1=100,  # for one by one alignment
                lambda2=0.001,  # 0.1,        # for kl_div category alignment
                lambda3=1,  # 10,         # for one to multi alignment
                lambda4=3000,  # 0.0001,         # for self-expression

                # training stage
                start_category_alignment=15000,

                # param for kl_div
                alpha=1,

                # param for contrastive
                furthest=0.3,

                # param for SSC
                weight_se=10,

                # param for alignment
                knn_exp=500,
                using_prob=True
            ),
        )

    else:
        raise Exception('Undefined data_name')
