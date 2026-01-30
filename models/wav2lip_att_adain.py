import torch
from torch import nn
from torch.nn import functional as F
from .conv import Conv2dTranspose, Conv2d, nonorm_Conv2d
from fightingcv_attention.attention.CBAM import CBAMBlock
from .adain import adaptive_instance_normalization as adain
from .FFC import FFCResnetBlock

class Wav2Lip(nn.Module):
    def __init__(self):
        super(Wav2Lip, self).__init__()
        #定义face_encoder的每一层通道空间注意力机制

        self.CBAMBlock_encoder = nn.ModuleList([
        nn.Sequential(CBAMBlock(channel=16,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=32,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=64,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=128,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=256,reduction=16,kernel_size=3)),
        ])

        #定义face_decoder的每一层通道空间注意力机制
        self.CBAMBlock_decoder = nn.ModuleList([
        nn.Sequential(CBAMBlock(channel=256,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=256,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=256,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=128,reduction=16,kernel_size=3)),
        nn.Sequential(CBAMBlock(channel=64,reduction=16,kernel_size=3)),
        ])

        # 定义多头注意力机制的层

        self.face_encoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2d(6, 16, kernel_size=7, stride=1, padding=3)), # 96,96

            nn.Sequential(Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 48,48
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True)),

            nn.Sequential(Conv2d(32, 64, kernel_size=3, stride=2, padding=1),    # 24,24
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True)),

            nn.Sequential(Conv2d(64, 128, kernel_size=3, stride=2, padding=1),   # 12,12
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True)),

            nn.Sequential(Conv2d(128, 256, kernel_size=3, stride=2, padding=1),       # 6,6
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 256, kernel_size=1, stride=1, padding=0))
            ])

        self.audio_encoder = nn.Sequential(
            Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(32, 64, kernel_size=3, stride=(3, 1), padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(64, 128, kernel_size=3, stride=3, padding=1),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),

            Conv2d(128, 256, kernel_size=3, stride=(3, 2), padding=1),
            Conv2d(256, 256, kernel_size=1, stride=1, padding=0),
            )

        self.face_decoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2d(256, 256, kernel_size=1, stride=1, padding=0),),   # B 256 6 6

            nn.Sequential(Conv2dTranspose(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),), # B 256 12, 12

            nn.Sequential(Conv2dTranspose(384, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),), # 24, 24

            nn.Sequential(Conv2dTranspose(320, 128, kernel_size=3, stride=2, padding=1, output_padding=1), 
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),), # 48, 48

            nn.Sequential(Conv2dTranspose(160, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),),]) # 96,96

        ffc_adain = []
        for i in range(9):
            cur_resblock = FFCResnetBlock(256, padding_type='reflect', 
                                          activation_layer=nn.ReLU,
                                          norm_layer=nn.BatchNorm2d,
                                          inline=True, enable_lfu=False,
                                          ratio_gin=0.75, ratio_gout=0.75)
            ffc_adain += [cur_resblock]
        
        self.ffc_adain = nn.ModuleList([*ffc_adain])

        self.output_block = nn.Sequential(Conv2d(80, 32, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()) 

    def forward(self, audio_sequences, face_sequences):
        # audio_sequences = (B, T, 1, 80, 16)
        B = audio_sequences.size(0)

        input_dim_size = len(face_sequences.size())
        if input_dim_size > 4:
            audio_sequences = torch.cat([audio_sequences[:, i] for i in range(audio_sequences.size(1))], dim=0)
            face_sequences = torch.cat([face_sequences[:, :, i] for i in range(face_sequences.size(2))], dim=0)

        #***************** 音频编码 ******************************************#
        audio_embedding = self.audio_encoder(audio_sequences) # B, 256, 1, 1

        feats = []
        x = face_sequences

        #******************** 图像编码 CBAM ***************************#
        for i in range(len(self.face_encoder_blocks)):      # B 256 6 6
            x = self.face_encoder_blocks[i](x)
            # 加入CBMA并短接
            y = self.CBAMBlock_encoder[i](x)
            x = x + y 
            # 结束
            feats.append(x)

        #***************** 图像解码 **********************#
        # 在此处先做特征融合 AdaIN x 9 B,256,6,6
        au = audio_embedding.clone()
        for i in range(len(self.ffc_adain)):
            x = self.ffc_adain[i](x, au)

        for i in range(len(self.face_decoder_blocks)):
            x = self.face_decoder_blocks[i](x)
            y = self.CBAMBlock_decoder[i](x)
            x = x + y

            try:
                x = torch.cat((x, feats[-1]), dim=1)    # 进行短接U-Net

            #********************* 错误排除 ***********************#
            except Exception as e:
                print(x.size())
                print(feats[-1].size())
                raise e

            feats.pop()

        x = self.output_block(x)        # B, 3, 96, 96

        if input_dim_size > 4:
            x = torch.split(x, B, dim=0) # [(B, C, H, W)]
            outputs = torch.stack(x, dim=2) # (B, C, T, H, W)

        else:
            outputs = x

        # print(outputs)
        return outputs

class Wav2Lip_disc_qual(nn.Module):
    def __init__(self):
        super(Wav2Lip_disc_qual, self).__init__()

        self.face_encoder_blocks = nn.ModuleList([
            nn.Sequential(nonorm_Conv2d(3, 32, kernel_size=7, stride=1, padding=3)), # 48,96

            nn.Sequential(nonorm_Conv2d(32, 64, kernel_size=5, stride=(1, 2), padding=2), # 48,48
            nonorm_Conv2d(64, 64, kernel_size=5, stride=1, padding=2)),

            nn.Sequential(nonorm_Conv2d(64, 128, kernel_size=5, stride=2, padding=2),    # 24,24
            nonorm_Conv2d(128, 128, kernel_size=5, stride=1, padding=2)),

            nn.Sequential(nonorm_Conv2d(128, 256, kernel_size=5, stride=2, padding=2),   # 12,12
            nonorm_Conv2d(256, 256, kernel_size=5, stride=1, padding=2)),

            nn.Sequential(nonorm_Conv2d(256, 512, kernel_size=3, stride=2, padding=1),       # 6,6
            nonorm_Conv2d(512, 512, kernel_size=3, stride=1, padding=1)),

            nn.Sequential(nonorm_Conv2d(512, 512, kernel_size=3, stride=2, padding=1),     # 3,3
            nonorm_Conv2d(512, 512, kernel_size=3, stride=1, padding=1),),

            nn.Sequential(nonorm_Conv2d(512, 512, kernel_size=3, stride=1, padding=0),     # 1, 1
            nonorm_Conv2d(512, 512, kernel_size=1, stride=1, padding=0)),])

        self.binary_pred = nn.Sequential(nn.Conv2d(512, 1, kernel_size=1, stride=1, padding=0), nn.Sigmoid())
        self.label_noise = .0

    def get_lower_half(self, face_sequences):
        # 得到下半脸
        return face_sequences[:, :, face_sequences.size(2)//2:]

    def to_2d(self, face_sequences):
        B = face_sequences.size(0)  # batchsize
        face_sequences = torch.cat([face_sequences[:, :, i] for i in range(face_sequences.size(2))], dim=0)
        return face_sequences

    def perceptual_forward(self, false_face_sequences):
        false_face_sequences = self.to_2d(false_face_sequences)
        false_face_sequences = self.get_lower_half(false_face_sequences)

        false_feats = false_face_sequences
        for f in self.face_encoder_blocks:
            false_feats = f(false_feats)

        # 计算二元交叉熵损失

        false_pred_loss = F.binary_cross_entropy(self.binary_pred(false_feats).view(len(false_feats), -1), 
                                        torch.ones((len(false_feats), 1)).cuda())

        return false_pred_loss

    def forward(self, face_sequences):
        # 把时间维度并入batchsize中，看作是3D变成2D
        face_sequences = self.to_2d(face_sequences)
        # 得到下半脸
        face_sequences = self.get_lower_half(face_sequences)

        x = face_sequences
        for f in self.face_encoder_blocks:
            x = f(x)

        return self.binary_pred(x).view(len(x), -1)


if __name__ == "__main__":

    net = Wav2Lip().cuda()
    x = torch.randn(4, 6, 5, 96, 96)
    x = x.cuda()
    x_mel = torch.randn(4, 5, 1, 80, 16)
    x_mel = x_mel.cuda()
    out = net(x_mel, x)
    print(out)
    


