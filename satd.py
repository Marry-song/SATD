import cv2
import numpy as np
import tensorly as tl
import scipy.io as sio
import os
import time

# 设置 tensorly 的后端为 numpy
tl.set_backend('numpy')

# ===================== 配置参数 =====================
trainplace = "D:\\dataset\\Color-FERET\\fenlei\\%d\\train%d\\%d.jpg"
saveplace = "D:\\test\\Color-FERET\\σ=1\\%d\\%d\\"

number = 5916
height = 96
width = 64
channel = 3

# 各维度降维后保留的维度（对应 J_n）
k0 = 96           # 高度维度（mode0 / U^(1)）
k2_global = 50    # 宽度维度（mode1 / U^(2)）全局最大值，用于外层循环
k3 = 3            # 通道维度（mode2 / U^(3)）

# 对应论文 Algorithm 1 与第 5.1 节参数设置
Tmax = 50         # 最大迭代次数 T
sigma = 1.0       # 自适应调节参数 σ
epsilon = 1e-6    # 收敛阈值 ε（论文默认 10^-6）


# ===================== 辅助函数（严格对应 Algorithm 1） =====================
def hosvd_init_full(X_centered):
    """
    对应 Algorithm 1 步骤 1：HOSVD 初始化。
    对拼接后的中心化样本张量沿 mode n (n=0,1,2) 展开，取左奇异向量矩阵。
    利用 X_(n) X_(n)^T = sum_i X_{i,(n)} X_{i,(n)}^T 的特征分解求取左奇异向量，
    与直接对大尺寸拼接展开矩阵做 SVD 数学等价，且避免内存峰值过大。
    """
    h, w, c, num = X_centered.shape
    G0 = np.zeros((h, h), dtype=np.float64)
    G1 = np.zeros((w, w), dtype=np.float64)
    G2 = np.zeros((c, c), dtype=np.float64)

    for i in range(num):
        Xi = X_centered[:, :, :, i].astype(np.float64)
        X0 = tl.unfold(Xi, mode=0)
        X1 = tl.unfold(Xi, mode=1)
        X2 = tl.unfold(Xi, mode=2)
        G0 += X0 @ X0.T
        G1 += X1 @ X1.T
        G2 += X2 @ X2.T

    U_full_list = []
    for G in (G0, G1, G2):
        G = (G + G.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(G)
        sorted_indices = np.argsort(eigenvalues)[::-1]
        U_full_list.append(eigenvectors[:, sorted_indices])

    return U_full_list[0], U_full_list[1], U_full_list[2]


def calculate_core_tensor(Xi, U1, U2, U3):
    """计算核心张量 Y_i = X_i ×1 U^(1)^T ×2 U^(2)^T ×3 U^(3)^T，对应式 (19)"""
    Yi = tl.tenalg.mode_dot(Xi, U1.T, mode=0)  # mode0: 高度
    Yi = tl.tenalg.mode_dot(Yi, U2.T, mode=1)  # mode1: 宽度
    Yi = tl.tenalg.mode_dot(Yi, U3.T, mode=2)  # mode2: 通道
    return Yi


def reconstruct_tensor(Yi, U1, U2, U3):
    """重构张量 X_hat_i = Y_i ×1 U^(1) ×2 U^(2) ×3 U^(3)，对应式 (19)"""
    X_hat = tl.tenalg.mode_dot(Yi, U1, mode=0)      # mode0: 高度
    X_hat = tl.tenalg.mode_dot(X_hat, U2, mode=1)   # mode1: 宽度
    X_hat = tl.tenalg.mode_dot(X_hat, U3, mode=2)   # mode2: 通道
    return X_hat


def calculate_residual_tensor(Xi, Yi, U1, U2, U3):
    """计算残差张量 E_i = X_i - X_hat_i，对应式 (19)"""
    X_hat = reconstruct_tensor(Yi, U1, U2, U3)
    return Xi - X_hat


def calculate_sample_weights(X_centered, U1, U2, U3, sigma):
    """
    对应 Algorithm 1 步骤 5-8、式 (24) 与式 (25)：
    固定投影矩阵，计算每个完整样本张量的残差范数与样本级权重 w_i^(t)。
    若 ||E_i^(t)||_F == 0，则按伪代码显式置为 (1 + sigma) / sigma。
    """
    num = X_centered.shape[3]
    weights = np.zeros(num, dtype=np.float64)

    for i in range(num):
        Xi = X_centered[:, :, :, i].astype(np.float64)
        Yi = calculate_core_tensor(Xi, U1, U2, U3)
        Ei = calculate_residual_tensor(Xi, Yi, U1, U2, U3)

        norm_F = float(np.linalg.norm(Ei.ravel(), 2))

        if norm_F == 0.0:
            weights[i] = (1.0 + sigma) / sigma
        else:
            weights[i] = (
                (1.0 + sigma) * (norm_F + 2.0 * sigma)
                / (2.0 * ((norm_F + sigma) ** 2))
            )

    return weights


def calculate_total_objective(X_centered, U1, U2, U3, sigma):
    """
    对应 Algorithm 1 步骤 3、15 及式 (20)：
    计算 SATD 原始目标函数 J(U) = sum_i (1 + sigma) * ||E_i||_F^2 / (||E_i||_F + sigma)。
    """
    num = X_centered.shape[3]
    total_obj = 0.0

    for i in range(num):
        Xi = X_centered[:, :, :, i].astype(np.float64)
        Yi = calculate_core_tensor(Xi, U1, U2, U3)
        Ei = calculate_residual_tensor(Xi, Yi, U1, U2, U3)

        norm_F = float(np.linalg.norm(Ei.ravel(), 2))
        total_obj += (1.0 + sigma) * (norm_F ** 2) / (norm_F + sigma)

    return total_obj


def update_U_for_mode(X_centered, U1, U2, U3, weights, mode, k_mode):
    """
    对应 Algorithm 1 步骤 10-14、式 (33)、(34) 与 (37)：
    固定样本权重，针对指定模态构造样本加权散度矩阵 S^(n, t+1) 并取前 J_n 个最大特征值对应的特征向量。
    """
    h, w, c, num = X_centered.shape

    if mode == 0:
        d = h
        k = k_mode
        U_fixed1, U_fixed2 = U2, U3
    elif mode == 1:
        d = w
        k = k_mode
        U_fixed1, U_fixed2 = U1, U3
    else:
        d = c
        k = k_mode
        U_fixed1, U_fixed2 = U1, U2

    S = np.zeros((d, d), dtype=np.float64)

    for i in range(num):
        Xi = X_centered[:, :, :, i].astype(np.float64)

        if mode == 0:
            Zi = tl.tenalg.mode_dot(Xi, U_fixed1.T, mode=1)
            Zi = tl.tenalg.mode_dot(Zi, U_fixed2.T, mode=2)
        elif mode == 1:
            Zi = tl.tenalg.mode_dot(Xi, U_fixed1.T, mode=0)
            Zi = tl.tenalg.mode_dot(Zi, U_fixed2.T, mode=2)
        else:
            Zi = tl.tenalg.mode_dot(Xi, U_fixed1.T, mode=0)
            Zi = tl.tenalg.mode_dot(Zi, U_fixed2.T, mode=1)

        Zi_mat = tl.unfold(Zi, mode=mode)
        wi = weights[i]
        S += wi * (Zi_mat @ Zi_mat.T)

    # 消除浮点误差造成的非严格对称
    S = (S + S.T) / 2.0

    # 对称特征分解并取最大的 k 个特征值对应的特征向量
    eigenvalues, eigenvectors = np.linalg.eigh(S)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    U_new = eigenvectors[:, sorted_indices[:k]]

    return U_new


# ===================== 主流程 =====================
for ab in range(60, 61, 40):
    print("noise:", ab)
    for ac in range(1, 6):
        print("train:", ac)

        total_start_time = time.time()

        # 按当前 (ab, ac) 创建保存目录
        current_save_dir = saveplace % (ab, ac)
        os.makedirs(current_save_dir, exist_ok=True)

        # ===================== 读取和预处理数据（中心化） =====================
        mean_tensor = np.zeros([height, width, channel], dtype=np.float32)
        img_tensor = np.zeros([height, width, channel, number], dtype=np.float32)

        print("读取并中心化样本...")
        for n in range(number):
            img_path = trainplace % (ab, ac, n)
            img = cv2.imread(img_path, 1)

            if img is None:
                raise FileNotFoundError(f"无法读取图像：{img_path}")

            img = img.astype(np.float32)
            if img.shape != (height, width, channel):
                img = cv2.resize(img, (width, height))

            img_tensor[:, :, :, n] = img
            mean_tensor += img

        mean_tensor /= number
        sio.savemat(os.path.join(current_save_dir, "junzhi.mat"), {'junzhi': mean_tensor})

        for n in range(number):
            img_tensor[:, :, :, n] -= mean_tensor

        # 预先计算 HOSVD 完整左奇异向量基（后续不同 K 直接切片，等价于 Algorithm 1 步骤 1）
        print("计算 HOSVD 初始化基底...")
        U1_hosvd, U2_hosvd, U3_hosvd = hosvd_init_full(img_tensor)

        # ===================== 外层循环：遍历宽度维度投影维度 K =====================
        for K in range(1, k2_global + 1, 2):
            print(f"\n==================== 当前宽度维度投影维度 K={K} ====================")

            # Algorithm 1 步骤 1：HOSVD 初始化 {U^(n,0)}
            U1 = U1_hosvd[:, :k0].copy()
            U2 = U2_hosvd[:, :K].copy()
            U3 = U3_hosvd[:, :k3].copy()

            # Algorithm 1 步骤 2：t <- 0
            t = 0

            # Algorithm 1 步骤 3：计算初始目标函数值 J^(0)
            initial_obj = calculate_total_objective(img_tensor, U1, U2, U3, sigma)
            obj_values = [initial_obj]
            print(f"初始目标函数值 J^(0): {initial_obj:.6f}")

            print("开始迭代重加权交替优化（Algorithm 1）...")

            # Algorithm 1 步骤 4-17：repeat ... until
            while True:
                # 步骤 5-8：固定投影矩阵，更新每个样本的自适应权重 w_i^(t)
                sample_weights = calculate_sample_weights(
                    img_tensor, U1, U2, U3, sigma
                )

                # 步骤 9-14：固定样本权重，按 Gauss-Seidel 顺序依次更新各模态投影矩阵
                U1_new = update_U_for_mode(
                    img_tensor, U1, U2, U3, sample_weights, mode=0, k_mode=k0
                )
                U2_new = update_U_for_mode(
                    img_tensor, U1_new, U2, U3, sample_weights, mode=1, k_mode=K
                )
                U3_new = update_U_for_mode(
                    img_tensor, U1_new, U2_new, U3, sample_weights, mode=2, k_mode=k3
                )

                U1, U2, U3 = U1_new, U2_new, U3_new

                # 步骤 15：计算新的目标函数值 J^(t+1)
                current_obj = calculate_total_objective(
                    img_tensor, U1, U2, U3, sigma
                )
                obj_values.append(current_obj)

                # 步骤 16：t <- t + 1
                t += 1

                # 步骤 17：判断终止条件
                prev_obj = obj_values[-2]
                relative_change = abs(current_obj - prev_obj) / max(abs(prev_obj), 1e-12)

                print(
                    f"迭代次数 t={t}, "
                    f"目标函数值 J^({t})={current_obj:.6f}, "
                    f"相对变化={relative_change:.6e}"
                )

                if relative_change < epsilon:
                    print(f"K={K} 在第 {t} 次迭代收敛")
                    break

                if t >= Tmax:
                    print(f"K={K} 达到最大迭代次数 {Tmax}，停止迭代")
                    break

            print(f"保存 K={K} 对应的投影矩阵和目标函数值...")
            np.savetxt(os.path.join(current_save_dir, "0.txt"), U1)
            np.savetxt(os.path.join(current_save_dir, f"1_{K}.txt"), U2)
            np.savetxt(os.path.join(current_save_dir, "2.txt"), U3)
            np.savetxt(os.path.join(current_save_dir, f"obj_values_K{K}.txt"), obj_values)

        print("\n所有 K 值计算完成！")

        total_end_time = time.time()
        total_elapsed_time = total_end_time - total_start_time
        minutes = int(total_elapsed_time // 60)
        seconds = total_elapsed_time % 60
        print(f"代码整体运行总耗时: {minutes} 分 {seconds:.2f} 秒")