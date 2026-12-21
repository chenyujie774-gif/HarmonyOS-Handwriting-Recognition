import { camera } from '@kit.CameraKit';
import { image } from '@kit.ImageKit';
import { fileIo } from '@kit.CoreFileKit';
import { common, abilityAccessCtrl, Permissions } from '@kit.AbilityKit';
import { router } from '@kit.ArkUI';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { BusinessError } from '@kit.BasicServicesKit';

const TAG: string = 'CameraPage';

/**
 * 从相机支持的 Profile 列表中选择分辨率最高的一个
 * 确保拍照和预览都使用最大可用分辨率，保留更多手写笔画细节
 */
function selectHighestResolutionProfile(profiles: camera.Profile[]): camera.Profile {
  let bestProfile: camera.Profile = profiles[0];
  let maxArea: number = bestProfile.size.width * bestProfile.size.height;
  for (let i = 1; i < profiles.length; i++) {
    const area: number = profiles[i].size.width * profiles[i].size.height;
    if (area > maxArea) {
      maxArea = area;
      bestProfile = profiles[i];
    }
  }
  hilog.info(0x0000, TAG, `Selected profile: ${bestProfile.size.width}x${bestProfile.size.height}`);
  return bestProfile;
}

@Entry
@Component
struct CameraPage {
  private cameraManager: camera.CameraManager | undefined = undefined;
  private cameraInput: camera.CameraInput | undefined = undefined;
  private previewOutput: camera.PreviewOutput | undefined = undefined;
  private photoOutput: camera.PhotoOutput | undefined = undefined;
  private captureSession: camera.CaptureSession | undefined = undefined;
  private imageReceiver: image.ImageReceiver | undefined = undefined;
  private xcomponentController: XComponentController = new XComponentController();
  private surfaceId: string = '';
  private context: common.UIAbilityContext | undefined = undefined;

  @State private isCapturing: boolean = false;
  @State private hasPermission: boolean = false;
  @State private errorMsg: string = '';

  aboutToAppear(): void {
    this.context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    this.requestCameraPermission();
  }

  aboutToDisappear(): void {
    this.releaseCamera();
  }

  private async requestCameraPermission(): Promise<void> {
    try {
      const atManager: abilityAccessCtrl.AtManager = abilityAccessCtrl.createAtManager();
      const permissions: Permissions[] = ['ohos.permission.CAMERA'];
      atManager.requestPermissionsFromUser(this.context, permissions).then((result) => {
        if (result.authResults[0] === 0) {
          this.hasPermission = true;
        } else {
          this.errorMsg = '相机权限被拒绝，无法使用拍照功能';
        }
      }).catch((error: BusinessError) => {
        hilog.error(0x0000, TAG, `请求权限失败: ${error.code} ${error.message}`);
        this.errorMsg = '请求相机权限失败';
      });
    } catch (error) {
      const err = error as BusinessError;
      hilog.error(0x0000, TAG, `请求权限失败: ${err.code} ${err.message}`);
      this.errorMsg = '请求相机权限失败';
    }
  }

  private async startCamera(): Promise<void> {
    if (!this.hasPermission || !this.context) {
      return;
    }
    try {
      // 1. 获取 CameraManager
      this.cameraManager = camera.getCameraManager(this.context);
      const cameras: Array<camera.CameraDevice> = this.cameraManager.getSupportedCameras();
      if (cameras.length === 0) {
        this.errorMsg = '未找到可用摄像头';
        return;
      }

      // 2. 创建 CameraInput
      this.cameraInput = this.cameraManager.createCameraInput(cameras[0]);
      await this.cameraInput.open();

      // 3. 获取支持的输出能力
      const capability: camera.CameraOutputCapability =
        this.cameraManager.getSupportedOutputCapability(cameras[0]);

      // 4. 创建 PreviewOutput - 选择最高分辨率的预览配置
      const previewProfile: camera.Profile = selectHighestResolutionProfile(capability.previewProfiles);
      this.previewOutput = this.cameraManager.createPreviewOutput(previewProfile, this.surfaceId);

      // 5. 选择最高分辨率的拍照配置，保留更多手写笔画细节
      const photoProfile: camera.Profile = selectHighestResolutionProfile(capability.photoProfiles);

      // 6. 创建 ImageReceiver，尺寸与拍照 Profile 匹配，避免分辨率不匹配导致的缩放损失
      this.imageReceiver = image.createImageReceiver(photoProfile.size.width, photoProfile.size.height,
        image.ImageFormat.JPEG, 8);
      const receiverSurfaceId: string = await this.imageReceiver.getReceivingSurfaceId();
      this.imageReceiver.on('imageArrival', () => {
        this.handlePhotoArrival();
      });

      // 7. 创建 PhotoOutput
      this.photoOutput = this.cameraManager.createPhotoOutput(photoProfile, receiverSurfaceId);

      // 8. 创建并配置 CaptureSession
      this.captureSession = this.cameraManager.createCaptureSession();
      this.captureSession.beginConfig();
      this.captureSession.addInput(this.cameraInput);
      this.captureSession.addOutput(this.previewOutput);
      this.captureSession.addOutput(this.photoOutput);
      await this.captureSession.commitConfig();
      await this.captureSession.start();
    } catch (error) {
      const err = error as BusinessError;
      hilog.error(0x0000, TAG, `启动相机失败: ${err.code} ${err.message}`);
      this.errorMsg = `启动相机失败: ${err.message}`;
    }
  }

  private async handlePhotoArrival(): Promise<void> {
    if (!this.imageReceiver) {
      return;
    }
    try {
      const photoImage: image.Image = await this.imageReceiver.readLatestImage();
      const component: image.Component = await photoImage.getComponent(image.ComponentType.JPEG);
      const buffer: ArrayBuffer = component.byteBuffer;

      // 保存到缓存文件
      const cacheDir: string = this.context!.cacheDir;
      const fileName: string = `photo_${Date.now()}.jpg`;
      const filePath: string = `${cacheDir}/${fileName}`;
      const file: fileIo.File = fileIo.openSync(filePath,
        fileIo.OpenMode.CREATE | fileIo.OpenMode.WRITE_ONLY);
      fileIo.writeSync(file.fd, buffer);
      fileIo.closeSync(file);

      // 释放 Image 资源
      photoImage.release();

      // 重置拍照状态
      this.isCapturing = false;

      // 通过 AppStorage 传递结果，返回上一页
      AppStorage.setOrCreate<string>('capturedPhotoUri', `file://${filePath}`);
      router.back();
    } catch (error) {
      const err = error as BusinessError;
      hilog.error(0x0000, TAG, `保存照片失败: ${err.code} ${err.message}`);
      this.errorMsg = `保存照片失败: ${err.message}`;
      this.isCapturing = false;
    }
  }

  private async capturePhoto(): Promise<void> {
    if (!this.photoOutput || this.isCapturing) {
      return;
    }
    try {
      this.isCapturing = true;
      const captureSetting: camera.PhotoCaptureSetting = {
        quality: camera.QualityLevel.QUALITY_LEVEL_HIGH
      };
      await this.photoOutput.capture(captureSetting);
    } catch (error) {
      const err = error as BusinessError;
      hilog.error(0x0000, TAG, `拍照失败: ${err.code} ${err.message}`);
      this.errorMsg = `拍照失败: ${err.message}`;
      this.isCapturing = false;
    }
  }

  private releaseCamera(): void {
    try {
      if (this.captureSession) {
        this.captureSession.stop();
        this.captureSession.release();
        this.captureSession = undefined;
      }
      if (this.previewOutput) {
        this.previewOutput.release();
        this.previewOutput = undefined;
      }
      if (this.photoOutput) {
        this.photoOutput.release();
        this.photoOutput = undefined;
      }
      if (this.cameraInput) {
        this.cameraInput.close();
        this.cameraInput = undefined;
      }
      if (this.imageReceiver) {
        this.imageReceiver.release();
        this.imageReceiver = undefined;
      }
    } catch (error) {
      hilog.error(0x0000, TAG, `释放相机资源失败: ${JSON.stringify(error)}`);
    }
  }

  build() {
    Column() {
      if (this.errorMsg) {
        // 错误提示
        Column() {
          Text(this.errorMsg)
            .fontSize(16)
            .fontColor('#FF0000')
            .textAlign(TextAlign.Center)
            .margin({ bottom: 20 })
          Button('返回')
            .width(120)
            .height(44)
            .onClick(() => router.back())
        }
        .width('100%')
        .height('100%')
        .justifyContent(FlexAlign.Center)
      } else if (this.hasPermission) {
        // 相机预览
        Stack() {
          XComponent({
            id: 'cameraXComponent',
            type: 'surface',
            controller: this.xcomponentController
          })
            .onLoad(() => {
              this.surfaceId = this.xcomponentController.getXComponentSurfaceId();
              this.startCamera();
            })
            .width('100%')
            .height('100%')

          // 底部拍照控制栏
          Row() {
            Button('取消')
              .width(80)
              .height(80)
              .fontSize(16)
              .backgroundColor('#00000000')
              .fontColor('#FFFFFF')
              .onClick(() => router.back())

            Button()
              .width(70)
              .height(70)
              .borderRadius(35)
              .backgroundColor('#FFFFFF')
              .border({ width: 4, color: '#CCCCCC' })
              .enabled(!this.isCapturing)
              .onClick(() => this.capturePhoto())

            // 占位，保持拍照按钮居中
            Text('拍照')
              .width(80)
              .height(80)
              .fontSize(16)
              .fontColor('#FFFFFF')
              .visibility(Visibility.Hidden)
          }
          .width('100%')
          .height(120)
          .backgroundColor('#80000000')
          .justifyContent(FlexAlign.SpaceEvenly)
          .alignItems(VerticalAlign.Center)
          .position({ x: 0, y: '100%' })
          .markAnchor({ x: 0, y: '100%' })
        }
        .width('100%')
        .height('100%')
      } else {
        // 等待权限
        Column() {
          LoadingProgress()
            .width(60)
            .height(60)
          Text('正在请求相机权限...')
            .fontSize(16)
            .fontColor('#666666')
            .margin({ top: 20 })
        }
        .width('100%')
        .height('100%')
        .justifyContent(FlexAlign.Center)
      }
    }
    .width('100%')
    .height('100%')
    .backgroundColor('#000000')
  }
}
