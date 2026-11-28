import torch
import torch.nn as nn


# =========================================================
# DOUBLE CONVOLUTION BLOCK
# =========================================================

class DoubleConv3D(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):
        super().__init__()

        self.block = nn.Sequential(

            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.InstanceNorm3d(
                out_channels,
                affine=True
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv3d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.InstanceNorm3d(
                out_channels,
                affine=True
            ),

            nn.ReLU(
                inplace=True
            )
        )


    def forward(
        self,
        x
    ):

        return self.block(
            x
        )


# =========================================================
# 3D U-NET
# =========================================================

class HippocampusUNet3D(nn.Module):

    def __init__(
        self,
        in_channels=1,
        out_channels=3
    ):
        super().__init__()


        # =================================================
        # ENCODER
        # =================================================

        self.enc1 = DoubleConv3D(
            in_channels,
            16
        )

        self.pool1 = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )


        self.enc2 = DoubleConv3D(
            16,
            32
        )

        self.pool2 = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )


        self.enc3 = DoubleConv3D(
            32,
            64
        )

        self.pool3 = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )


        # =================================================
        # BOTTLENECK
        # =================================================

        self.bottleneck = DoubleConv3D(
            64,
            128
        )


        # =================================================
        # DECODER
        # =================================================

        self.up3 = nn.ConvTranspose3d(
            128,
            64,
            kernel_size=2,
            stride=2
        )

        self.dec3 = DoubleConv3D(
            128,
            64
        )


        self.up2 = nn.ConvTranspose3d(
            64,
            32,
            kernel_size=2,
            stride=2
        )

        self.dec2 = DoubleConv3D(
            64,
            32
        )


        self.up1 = nn.ConvTranspose3d(
            32,
            16,
            kernel_size=2,
            stride=2
        )

        self.dec1 = DoubleConv3D(
            32,
            16
        )


        # =================================================
        # OUTPUT
        #
        # 3 channels:
        # 0 = background
        # 1 = anterior hippocampus
        # 2 = posterior hippocampus
        # =================================================

        self.output = nn.Conv3d(
            16,
            out_channels,
            kernel_size=1
        )


    # =====================================================
    # FORWARD
    # =====================================================

    def forward(
        self,
        x
    ):


        # -------------------------------------------------
        # Encoder
        # -------------------------------------------------

        e1 = self.enc1(
            x
        )

        p1 = self.pool1(
            e1
        )


        e2 = self.enc2(
            p1
        )

        p2 = self.pool2(
            e2
        )


        e3 = self.enc3(
            p2
        )

        p3 = self.pool3(
            e3
        )


        # -------------------------------------------------
        # Bottleneck
        # -------------------------------------------------

        b = self.bottleneck(
            p3
        )


        # -------------------------------------------------
        # Decoder level 3
        # -------------------------------------------------

        u3 = self.up3(
            b
        )

        u3 = torch.cat(
            [
                u3,
                e3
            ],
            dim=1
        )

        d3 = self.dec3(
            u3
        )


        # -------------------------------------------------
        # Decoder level 2
        # -------------------------------------------------

        u2 = self.up2(
            d3
        )

        u2 = torch.cat(
            [
                u2,
                e2
            ],
            dim=1
        )

        d2 = self.dec2(
            u2
        )


        # -------------------------------------------------
        # Decoder level 1
        # -------------------------------------------------

        u1 = self.up1(
            d2
        )

        u1 = torch.cat(
            [
                u1,
                e1
            ],
            dim=1
        )

        d1 = self.dec1(
            u1
        )


        # -------------------------------------------------
        # Final logits
        # -------------------------------------------------

        output = self.output(
            d1
        )


        return output


# =========================================================
# DIRECT TEST
# =========================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "\nHIPPOCAMPUS 3D U-NET TEST"
    )

    print(
        "=" * 70
    )


    print(
        "Device:",
        device
    )


    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )


    # =====================================================
    # MODEL
    # =====================================================

    model = HippocampusUNet3D(
        in_channels=1,
        out_channels=3
    ).to(device)


    # =====================================================
    # PARAMETER COUNT
    # =====================================================

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )


    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


    print(
        "\nTotal parameters:",
        total_parameters
    )

    print(
        "Trainable parameters:",
        trainable_parameters
    )


    # =====================================================
    # DUMMY INPUT
    # =====================================================

    x = torch.randn(
        1,
        1,
        64,
        64,
        64,
        device=device
    )


    print(
        "\nInput shape:",
        x.shape
    )


    # =====================================================
    # FORWARD PASS
    # =====================================================

    model.eval()


    with torch.no_grad():

        output = model(
            x
        )


    print(
        "Output shape:",
        output.shape
    )


    # =====================================================
    # PREDICTED MASK
    # =====================================================

    prediction = torch.argmax(
        output,
        dim=1
    )


    print(
        "Predicted mask shape:",
        prediction.shape
    )


    print(
        "Predicted label values:",
        torch.unique(
            prediction
        )
    )


    # =====================================================
    # MEMORY
    # =====================================================

    if torch.cuda.is_available():

        print(
            "\nGPU memory allocated:",
            f"{torch.cuda.memory_allocated() / 1024**2:.2f} MB"
        )

        print(
            "GPU memory reserved:",
            f"{torch.cuda.memory_reserved() / 1024**2:.2f} MB"
        )


    print(
        "\n3D U-Net architecture test successful!"
    )