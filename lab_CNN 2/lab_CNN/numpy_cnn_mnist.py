import numpy as np
import gzip
import os
import matplotlib.pyplot as plt


# ====================== 1. 基础工具函数（兼容任意维度） ======================
def relu(x):
    """兼容任意维度的ReLU激活"""
    return np.maximum(0, x)


def relu_backward(dout, x):
    """修复维度不匹配：统一按元素级处理，不依赖维度索引"""
    dx = dout.copy()
    # 直接按元素判断，兼容2维/4维
    dx[np.where(x <= 0)] = 0
    return dx


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def one_hot(y, num_classes):
    batch_size = y.shape[0]
    one_hot_y = np.zeros((batch_size, num_classes))
    one_hot_y[np.arange(batch_size), y] = 1
    return one_hot_y


# ====================== 2. 核心层（维度完全对齐） ======================
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.kernel = np.random.randn(kernel_size, kernel_size, in_channels, out_channels) * np.sqrt(
            2 / (in_channels * kernel_size ** 2))
        self.bias = np.zeros(out_channels)
        self.stride = stride
        self.padding = padding
        self.x = None  # 保存4维输入

    def forward(self, x):
        self.x = x  # x: (N, H, W, C)
        N, H, W, C = x.shape
        K, _, _, C_out = self.kernel.shape
        H_out = (H + 2 * self.padding - K) // self.stride + 1
        W_out = (W + 2 * self.padding - K) // self.stride + 1

        x_pad = np.pad(x, ((0, 0), (self.padding, self.padding), (self.padding, self.padding), (0, 0)), 'constant')
        out = np.zeros((N, H_out, W_out, C_out))

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                window = x_pad[:, h_start:h_start + K, w_start:w_start + K, :]
                out[:, i, j, :] = np.sum(window[:, :, :, :, None] * self.kernel[None, :, :, :, :],
                                         axis=(1, 2, 3)) + self.bias
        return out

    def backward(self, dout):
        N, H, W, C = self.x.shape
        K, _, _, C_out = self.kernel.shape
        H_out, W_out = dout.shape[1], dout.shape[2]

        x_pad = np.pad(self.x, ((0, 0), (self.padding, self.padding), (self.padding, self.padding), (0, 0)), 'constant')
        dx_pad = np.zeros_like(x_pad)
        self.d_kernel = np.zeros_like(self.kernel)  # 保存梯度供优化器使用
        self.d_bias = np.sum(dout, axis=(0, 1, 2))

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                window = x_pad[:, h_start:h_start + K, w_start:w_start + K, :]

                self.d_kernel += np.sum(window[:, :, :, :, None] * dout[:, i:i + 1, j:j + 1, None, :], axis=0)
                dx_pad[:, h_start:h_start + K, w_start:w_start + K, :] += np.sum(
                    self.kernel[None, :, :, :, :] * dout[:, i:i + 1, j:j + 1, None, :], axis=4)

        dx = dx_pad[:, self.padding:-self.padding, self.padding:-self.padding, :] if self.padding > 0 else dx_pad
        # 归一化梯度(除以batch size)
        self.d_kernel /= N
        self.d_bias /= N
        return dx


class MaxPool2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.mask = None
        self.x_shape = None

    def forward(self, x):
        self.x_shape = x.shape  # x: (N, H, W, C)
        N, H, W, C = x.shape
        H_out = (H - self.pool_size) // self.stride + 1
        W_out = (W - self.pool_size) // self.stride + 1
        out = np.zeros((N, H_out, W_out, C))
        self.mask = np.zeros_like(x)

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                window = x[:, h_start:h_start + self.pool_size, w_start:w_start + self.pool_size, :]
                max_val = np.max(window, axis=(1, 2))
                out[:, i, j, :] = max_val

                for n in range(N):
                    for c in range(C):
                        idx = np.unravel_index(np.argmax(window[n, :, :, c]), (self.pool_size, self.pool_size))
                        self.mask[n, h_start + idx[0], w_start + idx[1], c] = 1
        return out

    def backward(self, dout):
        N, H_out, W_out, C = dout.shape
        H, W = self.x_shape[1], self.x_shape[2]
        dx = np.zeros(self.x_shape)

        for i in range(H_out):
            for j in range(W_out):
                h_start = i * self.stride
                w_start = j * self.stride
                dx[:, h_start:h_start + self.pool_size, w_start:w_start + self.pool_size, :] += dout[:, i:i + 1,
                                                                                                j:j + 1, :] * self.mask[
                                                                                                              :,
                                                                                                              h_start:h_start + self.pool_size,
                                                                                                              w_start:w_start + self.pool_size,
                                                                                                              :]
        return dx


class Dense:
    def __init__(self, in_features, out_features):
        self.w = np.random.randn(in_features, out_features) * np.sqrt(2 / in_features)
        self.b = np.zeros(out_features)
        self.x = None  # 保存原始输入（4维/2维）
        self.x_flat = None  # 保存展平后的输入（2维）

    def forward(self, x):
        self.x = x  # 原始输入（4维：N,14,14,16）
        N = x.shape[0]
        # 展平并保存
        self.x_flat = x.reshape(N, -1) if len(x.shape) == 4 else x  # 2维：N,3136
        return np.dot(self.x_flat, self.w) + self.b  # 输出：N,128

    def backward(self, dout):
        # dout: 2维（N,128）
        N = self.x_flat.shape[0]
        self.d_w = np.dot(self.x_flat.T, dout)  # 保存梯度供优化器使用
        self.d_b = np.sum(dout, axis=0)

        # 归一化梯度
        self.d_w /= N
        self.d_b /= N

        # 计算输入梯度并还原形状
        dx_flat = np.dot(dout, self.w.T)
        dx = dx_flat.reshape(self.x.shape)  # 4维：N,14,14,16
        return dx


class CrossEntropyLoss:
    def forward(self, y_pred, y_true):
        self.y_pred = softmax(y_pred)  # y_pred: N,10
        self.y_true = y_true
        self.N = y_pred.shape[0]
        loss = -np.sum(y_true * np.log(self.y_pred + 1e-8)) / self.N
        return loss

    def backward(self):
        return (self.y_pred - self.y_true) / self.N  # 输出：N,10


class Dropout:
    """Dropout层 - 防止过拟合"""
    def __init__(self, rate=0.5):
        """
        参数:
            rate: 失活概率(dropout rate)
        """
        self.rate = rate
        self.mask = None
    
    def forward(self, x, training=True):
        """
        前向传播
        参数:
            x: 输入数据
            training: 是否在训练模式
        """
        if not training:
            return x
        # 生成掩码(1-失活概率为保留概率)
        self.mask = (np.random.binomial(1, 1 - self.rate, size=x.shape) 
                     / (1 - self.rate))
        return x * self.mask
    
    def backward(self, dout):
        """反向传播"""
        return dout * self.mask


class MomentumOptimizer:
    """动量梯度下降优化器"""
    def __init__(self, params, lr=0.01, momentum=0.9):
        """
        参数:
            params: 参数字典 {'layer_name_param': numpy_array}
            lr: 学习率
            momentum: 动量系数
        """
        self.lr = lr
        self.momentum = momentum
        # 为每个参数初始化速度(velocity)
        self.velocity = {k: np.zeros_like(v) for k, v in params.items()}
    
    def update(self, params, grads):
        """
        使用动量更新参数
        参数:
            params: 参数字典
            grads: 梯度字典(与params键对应)
        """
        for key in params.keys():
            # v_t = β * v_{t-1} + lr * grad
            self.velocity[key] = (self.momentum * self.velocity[key] + 
                                  self.lr * grads[key])
            # w_t = w_{t-1} - v_t
            params[key] -= self.velocity[key]


# ====================== 3. CNN模型（保存中间ReLU输出） ======================
class CNN:
    def __init__(self):
        self.conv1 = Conv2D(1, 32, 5, 1, 2)  # 32个卷积核,5x5大小,padding=2保持尺寸
        self.pool1 = MaxPool2D(2, 2)
        self.fc1 = Dense(14 * 14 * 32, 256)  # 增加神经元至256
        self.dropout1 = Dropout(0.5)  # 在fc1后添加dropout
        self.fc2 = Dense(256, 128)  # 新增第二个全连接层
        self.dropout2 = Dropout(0.5)  # 在fc2后添加dropout
        self.fc3 = Dense(128, 10)   # 输出层
        self.loss_fn = CrossEntropyLoss()
        
        # 初始化动量优化器
        self.optimizer = MomentumOptimizer(
            params=self._get_params(),
            lr=0.01,
            momentum=0.9
        )
        
        # 保存中间层ReLU输出（关键！）
        self.relu1_out = None  # conv1后的ReLU输出（4维）
        self.relu2_out = None  # fc1后的ReLU输出（2维）
        self.relu3_out = None  # fc2后的ReLU输出（2维）
    
    def _get_params(self):
        """获取所有可训练参数"""
        return {
            'conv1_kernel': self.conv1.kernel,
            'conv1_bias': self.conv1.bias,
            'fc1_w': self.fc1.w,
            'fc1_b': self.fc1.b,
            'fc2_w': self.fc2.w,
            'fc2_b': self.fc2.b,
            'fc3_w': self.fc3.w,
            'fc3_b': self.fc3.b
        }
    
    def _get_grads(self):
        """获取所有梯度"""
        return {
            'conv1_kernel': self.conv1.d_kernel,
            'conv1_bias': self.conv1.d_bias,
            'fc1_w': self.fc1.d_w,
            'fc1_b': self.fc1.d_b,
            'fc2_w': self.fc2.d_w,
            'fc2_b': self.fc2.d_b,
            'fc3_w': self.fc3.d_w,
            'fc3_b': self.fc3.d_b
        }

    def forward(self, x, training=True):
        # 卷积+ReLU
        x = self.conv1.forward(x)
        self.relu1_out = relu(x)  # 保存ReLU输出
        # 池化
        x = self.pool1.forward(self.relu1_out)
        # 全连接1+ReLU+Dropout
        x = self.fc1.forward(x)
        self.relu2_out = relu(x)  # 保存ReLU输出
        x = self.dropout1.forward(self.relu2_out, training=training)  # 添加dropout
        # 全连接2+ReLU+Dropout
        x = self.fc2.forward(x)
        self.relu3_out = relu(x)  # 保存ReLU输出
        x = self.dropout2.forward(self.relu3_out, training=training)  # 添加dropout
        # 全连接3(输出层)
        x = self.fc3.forward(x)
        return x

    def train_step(self, x, y):
        # 前向传播(训练模式)
        y_pred = self.forward(x, training=True)
        loss = self.loss_fn.forward(y_pred, y)

        # 反向传播（维度完全对齐）
        dout = self.loss_fn.backward()  # N,10

        # 全连接3反向
        dout = self.fc3.backward(dout)  # N,128

        # dropout2反向
        dout = self.dropout2.backward(dout)  # N,128

        # fc2后ReLU反向（用保存的2维ReLU输出）
        dout = relu_backward(dout, self.relu3_out)  # 维度匹配：都是2维

        # 全连接2反向
        dout = self.fc2.backward(dout)  # N,256

        # dropout1反向
        dout = self.dropout1.backward(dout)  # N,256

        # fc1后ReLU反向（用保存的2维ReLU输出）
        dout = relu_backward(dout, self.relu2_out)  # 维度匹配：都是2维

        # 全连接1反向
        dout = self.fc1.backward(dout)  # N,14,14,32

        # 池化反向
        dout = self.pool1.backward(dout)  # N,28,28,32

        # conv1后ReLU反向（用保存的4维ReLU输出）
        dout = relu_backward(dout, self.relu1_out)  # 维度匹配：都是4维

        # 卷积反向
        self.conv1.backward(dout)

        # 使用动量优化器更新所有参数
        self.optimizer.update(self._get_params(), self._get_grads())

        # 计算准确率
        acc = np.sum(np.argmax(y_pred, axis=1) == np.argmax(y, axis=1)) / x.shape[0]
        return loss, acc


# ====================== 4. 加载MNIST（本地版） ======================
def load_mnist():
    data_dir = os.path.join(os.path.dirname(__file__), 'mnist_data')
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    # 检查文件
    files = [
        'train-images-idx3-ubyte.gz',
        'train-labels-idx1-ubyte.gz',
        't10k-images-idx3-ubyte.gz',
        't10k-labels-idx1-ubyte.gz'
    ]
    missing = [f for f in files if not os.path.exists(os.path.join(data_dir, f))]
    if missing:
        raise FileNotFoundError(
            f"\nPlease download these files to {data_dir}:\n{missing}\nDownload URL: https://ossci-datasets.s3.amazonaws.com/mnist/")

    # 加载并预处理
    with gzip.open(os.path.join(data_dir, 'train-images-idx3-ubyte.gz'), 'rb') as f:
        x_train = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28, 1).astype(np.float32) / 255.0
    with gzip.open(os.path.join(data_dir, 'train-labels-idx1-ubyte.gz'), 'rb') as f:
        y_train = one_hot(np.frombuffer(f.read(), np.uint8, offset=8), 10)
    with gzip.open(os.path.join(data_dir, 't10k-images-idx3-ubyte.gz'), 'rb') as f:
        x_test = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28, 1).astype(np.float32) / 255.0
    with gzip.open(os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz'), 'rb') as f:
        y_test = one_hot(np.frombuffer(f.read(), np.uint8, offset=8), 10)

    # 使用完整数据集
    return (x_train, y_train), (x_test, y_test)


# ====================== 5. 可视化函数 ======================
def plot_prediction_samples(model, x_test, y_test, num_samples=10, save_path='prediction_samples.png'):
    """
    绘制测试样本预测结果图
    :param model: 训练好的模型
    :param x_test: 测试图像数据
    :param y_test: 测试标签（独热编码）
    :param num_samples: 展示的样本数量
    :param save_path: 保存路径
    """
    # 随机选择样本
    indices = np.random.choice(range(len(x_test)), num_samples, replace=False)
    x_samples = x_test[indices]
    y_true = y_test[indices]

    # 预测
    y_pred = model.forward(x_samples)
    y_pred_labels = np.argmax(y_pred, axis=1)
    y_true_labels = np.argmax(y_true, axis=1)

    # 绘制图像
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()

    for i in range(num_samples):
        ax = axes[i]
        img = x_samples[i].reshape(28, 28)

        # 显示图像
        ax.imshow(img, cmap='gray')

        # 设置标题
        true_label = y_true_labels[i]
        pred_label = y_pred_labels[i]

        # 绿色表示正确,红色表示错误
        if true_label == pred_label:
            color = 'green'
            title = f"True: {true_label}\nPred: {pred_label}\n✓ Correct"
        else:
            color = 'red'
            title = f"True: {true_label}\nPred: {pred_label}\n✗ Wrong"

        ax.set_title(title, color=color, fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()  # 关闭图形避免内存泄漏


def plot_training_curve(history, save_path='training_curve.png'):
    """
    绘制训练曲线图表
    :param history: 训练历史记录，包含train_loss, train_acc, test_loss, test_acc
    :param save_path: 保存路径
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 绘制损失曲线（左侧Y轴）
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12, color='tab:blue')
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['test_loss'], 'b--o', label='Test Loss', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(alpha=0.3)

    # 创建右侧Y轴绘制准确率曲线
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', fontsize=12, color='tab:red')
    ax2.plot(epochs, history['train_acc'], 'r-s', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['test_acc'], 'r--s', label='Test Accuracy', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='tab:red')

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    plt.title('Training Curve: Loss and Accuracy', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()  # 关闭图形避免内存泄漏


# ====================== 6. 主训练流程（极简稳定） ======================
def main():
    # 1. 加载数据
    try:
        (x_train, y_train), (x_test, y_test) = load_mnist()
        print(f"✅ Data loaded successfully: Train set{x_train.shape}, Test set{x_test.shape}")
    except FileNotFoundError as e:
        print(e)
        return

    # 2. 初始化模型
    model = CNN()
    epochs = 20
    batch_size = 32
    print("\n🚀 Start training (20 epochs for full training)...")

    # 3. 训练循环
    # 扩展历史记录，保存更多指标
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }

    for epoch in range(epochs):
        # 打乱数据
        idx = np.random.permutation(len(x_train))
        x_train_shuf = x_train[idx]
        y_train_shuf = y_train[idx]

        total_loss = 0
        total_acc = 0
        batches = len(x_train) // batch_size

        # 批次训练
        for i in range(batches):
            start = i * batch_size
            end = start + batch_size
            batch_x = x_train_shuf[start:end]
            batch_y = y_train_shuf[start:end]

            loss, acc = model.train_step(batch_x, batch_y)
            total_loss += loss
            total_acc += acc

            # 打印进度
            if (i + 1) % 50 == 0:
                print(f"  Batch {i + 1}/{batches} | Loss:{loss:.4f} | Accuracy:{acc:.4f}")

        # 计算本轮指标
        avg_loss = total_loss / batches
        avg_acc = total_acc / batches
        history['train_loss'].append(avg_loss)
        history['train_acc'].append(avg_acc)

        # 测试集评估(关闭dropout)
        test_pred = model.forward(x_test, training=False)
        test_loss = model.loss_fn.forward(test_pred, y_test)
        test_acc = np.sum(np.argmax(test_pred, axis=1) == np.argmax(y_test, axis=1)) / len(x_test)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"\n📌 Epoch{epoch + 1}/{epochs}")
        print(f"   Avg Train Loss: {avg_loss:.4f} | Avg Train Accuracy: {avg_acc:.4f}")
        print(f"   Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

    # 4. 基础可视化（修复中文+后端兼容）
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    print("\n📊 Generating training curve...")
    plot_training_curve(history, save_path='training_curve.png')

    print("\n🖼️ Generating prediction samples...")
    plot_prediction_samples(model, x_test, y_test, num_samples=5, save_path='prediction_samples.png')

    # 5. 高级可视化（实验报告图表）
    print("\n" + "="*60)
    print("🎨 Generating additional visualizations for experiment report...")
    print("="*60)
    
    try:
        from visualizations import generate_all_visualizations
        generate_all_visualizations(model, x_test, y_test)
    except ImportError:
        print("⚠️  visualizations.py not found, skipping advanced visualizations")
        print("💡 To generate all report figures, ensure visualizations.py is in the same directory")

    print("\n🎉 Training completed!")
    print("📁 Generated files:")
    print("   - training_curve.png (训练曲线图表)")
    print("   - prediction_samples.png (测试样本预测结果图)")
    print("   - confusion_matrix.png (混淆矩阵)")
    print("   - conv_kernels.png (卷积核可视化)")
    print("   - feature_maps.png (特征图可视化)")


if __name__ == '__main__':
    main()