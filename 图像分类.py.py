import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt
from d2l import torch as d2l


'''获取数据集'''
# 测试集会返回图片+类别， 
# 验证集会返回图片+文件名
class CIFAR10Dataset(Dataset):
    def __init__(self, image_dir, labels_file=None, transform=None, is_train=True):
        """
        Args:
            image_dir (str): 图像文件夹路径
            labels_file (str): 标签CSV文件路径
            transform: 图像变换
            is_train (bool): 是否为训练集
        """
        self.image_dir = image_dir
        self.transform = transform
        self.is_train = is_train
        
        if is_train and labels_file:
            # 读取训练标签
            self.labels_df = pd.read_csv(labels_file)
            self.image_names = self.labels_df['id'].tolist()  # 假设CSV中有'id'列
            self.labels = self.labels_df['label'].tolist()    # 假设CSV中有'label'列
        else:
            # 测试集，没有标签
            # listdir返回一个所有文件名的列表
            self.image_names = os.listdir(image_dir)
            self.labels = None
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        
        # 构建完整的图像路径
        if self.is_train:
            img_path = os.path.join(self.image_dir, f"{img_name}.png")  # 根据实际文件扩展名调整
        else:
            img_path = os.path.join(self.image_dir, img_name)
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        if self.is_train:
            label = self.labels[idx]
            # 将标签转换为数值（如果CSV中是字符串标签）
            if isinstance(label, str):
                label = self.label_to_index(label)
            return image, label
        else:
            return image, img_name  # 测试集返回图像和文件名

    def label_to_index(self, label):
        """将字符串标签转换为数值索引"""
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
        return class_names.index(label)

'''数据预处理'''
# 这里的有讲究，
# 训练集{训练集（train_subset），验证集（val_subset）}
# 测试集{测试集（test_load）}用于提交的
# 数据增强
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),  # 新增
    transforms.RandomRotation(10),  # 新增
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 新增平移
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # 替换Resize
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
)
test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
)

# 创建数据实例
train_dataset = CIFAR10Dataset( 
    image_dir=r'F:\深度学习\课件\jupyterCode\mytExercise\data\cifar-10\train',  # 解压后的训练图像文件夹
    labels_file=r'F:\深度学习\课件\jupyterCode\mytExercise\data\cifar-10\trainLabels.csv',
    transform=train_transform,
    is_train=True
)

test_dataset = CIFAR10Dataset(
    image_dir=r'F:\深度学习\课件\jupyterCode\mytExercise\data\cifar-10\test',
    transform=test_transform,
    is_train=False                
)
# 划分训练集和验证集
train_size = int(0.8*len(train_dataset))
val_size = len(train_dataset) - train_size
train_subset, val_subset = random_split(train_dataset,[train_size, val_size])

# 创建数据加载器
batch_size = 32
train_load = DataLoader(
    train_subset,
    batch_size=batch_size,
    shuffle=True
)
val_load = DataLoader(
    val_subset,
    batch_size=batch_size,
    shuffle=False
)
test_load = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)


'''设计微调模型(初始化)'''

pretrained_net = models.resnet18(pretrained =True)
pretrained_net.fc  = nn.Sequential(
    nn.Dropout(0.2),    # 第一层：35%
    nn.Linear(pretrained_net.fc.in_features, 1024),
    nn.ReLU(inplace=True),
    nn.BatchNorm1d(1024),
    nn.Dropout(0.15),    # 第二层：25%  
    nn.Linear(1024, 512),
    nn.ReLU(inplace=True),
    nn.BatchNorm1d(512),
    nn.Dropout(0.1),    # 第三层：15%
    nn.Linear(512, 10)
)
nn.init.xavier_uniform_(pretrained_net.fc[1].weight)   # 第一层Linear
nn.init.xavier_uniform_(pretrained_net.fc[5].weight)   # 第二层Linear  
nn.init.xavier_uniform_(pretrained_net.fc[9].weight)   # 第三层Linear


'''添加了带有早停逻辑的训练函数'''
def train_ch13(net, train_iter, test_iter, loss, trainer,scheduler, num_epochs,
               devices=d2l.try_all_gpus(), patience=10):
    """Train a model with mutiple GPUs with early stopping.
    
    Defined in :numref:`sec_image_augmentation`"""
    timer, num_batches = d2l.Timer(), len(train_iter)
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    
    # 早停相关变量
    best_test_acc = 0.0
    patience_counter = 0
    best_model_state = None
    best_epoch = 0
    
    print(f"开始训练，最大轮次: {num_epochs}, 早停耐心值: {patience}")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        # 获取当前学习率
        current_lr = scheduler.get_last_lr()[0]
        metric = d2l.Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(
                net, features, labels, loss, trainer, devices)
            metric.add(l, acc, labels.shape[0], labels.numel())
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        
        test_acc = d2l.evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
        if epoch % 2 == 0:  # 每2个epoch刷新一次
            plt.pause(0.1)
        
        train_loss = metric[0] / metric[2]
        train_acc = metric[1] / metric[3]
        
        print(f'Epoch {epoch+1}: loss {train_loss:.3f}, train acc {train_acc:.3f}, test acc {test_acc:.3f}')
        print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on {str(devices)}')
        # 更新学习率
        scheduler.step()
        
        
        # 早停逻辑
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            best_epoch = epoch + 1
            # 保存最佳模型状态（注意：由于使用了DataParallel，需要保存net.module的状态）
            best_model_state = net.module.state_dict().copy()
            print(f'✅ 新的最佳测试准确率: {test_acc:.3f}, 保存模型')
            
            # 自动保存最佳模型到文件
            torch.save(best_model_state, 'best_model_early_stop.pth')
            print(f'💾 模型已保存为: best_model_early_stop.pth')
        else:
            patience_counter += 1
            print(f'⏳ 测试准确率未提升, 耐心计数: {patience_counter}/{patience}')
        
        # 检查是否触发早停
        if patience_counter >= patience:
            print(f'🛑 早停触发! 在第 {epoch+1} 轮停止训练')
            print(f'🏆 最佳测试准确率: {best_test_acc:.3f} (在第 {best_epoch} 轮达到)')
            break
    
    # 恢复最佳模型状态
    if best_model_state is not None:
        net.module.load_state_dict(best_model_state)
        print(f'✅ 已加载最佳模型 (第 {best_epoch} 轮), 测试准确率: {best_test_acc:.3f}')
    
    return net, best_test_acc




'''训练模型'''
# param_group最后一层的参数与其他层的学习率是不是一样的
def train_fine_tuning(net,train_iter,test_iter, learning_rate, num_epochs=30, param_group=True):
    devices = d2l.try_all_gpus()
    loss = nn.CrossEntropyLoss(reduction='none')
    if param_group:
        # 排除fc层的实际参数
        param_1x = [param for name, param in net.named_parameters() 
                    if name not in ['fc.1.weight', 'fc.1.bias','fc.5.weight', 'fc.5.bias','fc.9.weight', 'fc.9.bias']]  # 只排除实际存在的参数

        
        # 只包含fc层的实际参数,因为dropout层没有可训练的参数，所以要分开
        fc_params = [param for name, param in net.named_parameters() 
                    if name in ['fc.1.weight', 'fc.1.bias','fc.5.weight', 'fc.5.bias','fc.9.weight', 'fc.9.bias']]  # 只包含实际存在的参数
        
        trainer = torch.optim.Adam([
            {'params': param_1x,'lr': learning_rate * 0.1}, 
            {'params': fc_params, 'lr': learning_rate * 10}
        ], lr=learning_rate, weight_decay=0.01)
    else:
        trainer = torch.optim.Adam(net.parameters(), lr = learning_rate, weight_decay=0.01)
    
    # 添加学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, step_size=10, gamma=0.5)  # 每10个epoch学习率减半
        
    trained_net, best_acc= train_ch13(net, train_iter, test_iter, loss, trainer,scheduler, num_epochs, devices)
    return trained_net, best_acc
    
trained_net, best_acc = train_fine_tuning(pretrained_net, train_load, val_load,0.001)
print(f"🎯 最终最佳验证准确率: {best_acc:.3f}")
d2l.plt.show()






'''提交测试集的'''
def generate_kaggle_submission(net, test_loader, submission_file='submission.csv'):
    """
    生成Kaggle提交文件
    
    Args:
        net: 训练好的模型
        test_loader: 测试集数据加载器
        submission_file: 输出文件名
    """
    net.eval()
    devices = d2l.try_all_gpus()
    net = net.to(devices[0])
    
    all_predictions = []
    all_ids = []  # 改为all_ids更准确
    
    print("开始生成测试集预测...")
    
    with torch.no_grad():
        for batch_idx, (images, filenames) in enumerate(test_loader):
            images = images.to(devices[0])
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            
            # 将在GPU中预测的结果转移到cpu上，并转为numpy数组
            all_predictions.extend(predicted.cpu().numpy())
            
            # 提取纯数字ID（去掉文件扩展名）
            for filename in filenames:
                # 假设文件名格式为 "1.png", "2.png" 等
                file_id = filename.split('.')[0]  # 去掉扩展名，只保留数字部分
                all_ids.append(file_id)
            
            if (batch_idx + 1) % 10 == 0:
                print(f'已处理 {len(all_predictions)} 个样本...')
    
    # 将数字标签转换为类别名称
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                  'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 创建提交DataFrame
    submission_df = pd.DataFrame({
        'id': all_ids,  # 使用纯数字ID
        'label': [class_names[pred] for pred in all_predictions]
    })
    
    # 按ID排序（确保顺序正确）
    submission_df['id'] = submission_df['id'].astype(int)  # 确保id是整数类型
    submission_df = submission_df.sort_values('id').reset_index(drop=True)
    
    # 保存为CSV文件
    submission_df.to_csv(submission_file, index=False)
    
    # 打印统计信息
    print(f"\n=== 提交文件生成完成 ===")
    print(f"文件保存为: {submission_file}")
    print(f"总样本数: {len(submission_df)}")
    print(f"ID范围: {submission_df['id'].min()} ~ {submission_df['id'].max()}")
    print(f"各类别分布:")
    label_counts = submission_df['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        print(f"  {label}: {count} 个样本 ({count/len(submission_df)*100:.1f}%)")
    
    # 显示前几行
    print(f"\n前5行预览:")
    print(submission_df.head())
    
    return submission_df

# 使用示例
submission = generate_kaggle_submission(trained_net, test_load, 'my_submission.csv')