import { promptAction, router } from '@kit.ArkUI';
import { selectSingleImage } from '../services/ImageInputService';
import {
  initRecognizer,
  recognizeImage,
  recognizeMultiImage,
  releaseRecognizer
} from '../services/RecognitionService';
import {
  MultiCharacterResult,
  MultiRecognitionResult,
  RecognitionCandidate,
  RecognitionResult
} from '../models/RecognitionResult';
import { MultiTextLayout } from '../recognizer/MultiCharacterSegmenter';

@Entry
@Component
struct Index {
  @State private isLoggedIn: boolean = false;
  @State private account: string = '';
  @State private password: string = '';
  @State private previewUri: string = '';
  @State private isRecognizing: boolean = false;
  @State private isRecognizerReady: boolean = false;
  @State private result: RecognitionResult | undefined = undefined;
  @State private multiResult: MultiRecognitionResult | undefined = undefined;
  @State private errorMessage: string = '';
  @State private forceInvert: boolean = false;
  @State private recognitionMode: string = 'SINGLE';
  @State private multiLayout: string = 'AUTO';

  onPageShow(): void {
    // 从相机页返回时 aboutToDisappear() 可能已释放模型，因此这里再次保证初始化。
    this.ensureRecognizerReady();

    const capturedUri: string = AppStorage.get<string>('capturedPhotoUri') ?? '';
    if (capturedUri) {
      this.previewUri = capturedUri;
      this.result = undefined;
      this.multiResult = undefined;
      this.errorMessage = '';
      AppStorage.setOrCreate<string>('capturedPhotoUri', '');
    }
  }

  aboutToDisappear(): void {
    try {
      releaseRecognizer();
      this.isRecognizerReady = false;
    } catch (error) {
      console.error(`Failed to release recognizer: ${JSON.stringify(error)}`);
    }
  }

  private ensureRecognizerReady(): void {
    this.isRecognizerReady = false;
    initRecognizer().then(() => {
      this.isRecognizerReady = true;
    }).catch((error: Error) => {
      this.isRecognizerReady = false;
      console.error(`Failed to init recognizer: ${JSON.stringify(error)}`);
      this.errorMessage = `识别器初始化失败: ${error.message}`;
    });
  }

  private showError(error: Error | string): void {
    this.errorMessage = typeof error === 'string' ? error : error.message;
    try {
      promptAction.showToast({ message: this.errorMessage, duration: 3000 });
    } catch (toastError) {
      console.error(`Failed to show toast: ${JSON.stringify(toastError)}`);
    }
  }

  private resetRecognitionResults(): void {
    this.result = undefined;
    this.multiResult = undefined;
    this.errorMessage = '';
  }

  private async chooseImage(): Promise<void> {
    try {
      this.previewUri = await selectSingleImage();
      this.resetRecognitionResults();
    } catch (error) {
      this.showError(error as Error);
    }
  }

  private async takePhoto(): Promise<void> {
    try {
      router.pushUrl({ url: 'pages/CameraPage' });
    } catch (error) {
      this.showError(error as Error);
    }
  }

  private selectedMultiLayout(): MultiTextLayout {
    if (this.multiLayout === 'HORIZONTAL') return MultiTextLayout.HORIZONTAL;
    if (this.multiLayout === 'VERTICAL') return MultiTextLayout.VERTICAL;
    return MultiTextLayout.AUTO;
  }

  private async recognize(): Promise<void> {
    if (!this.previewUri || this.isRecognizing) return;
    this.isRecognizing = true;
    this.errorMessage = '';

    try {
      if (!this.isRecognizerReady) {
        await initRecognizer();
        this.isRecognizerReady = true;
      }
      if (this.recognitionMode === 'MULTI') {
        this.result = undefined;
        this.multiResult = await recognizeMultiImage(
          this.previewUri,
          this.forceInvert,
          this.selectedMultiLayout()
        );

        const targetMs: number = Math.max(800, this.multiResult.charCount * 600);
        if (this.multiResult.elapsedMs > targetMs) {
          promptAction.showToast({
            message: `多字识别耗时 ${this.multiResult.elapsedMs} ms，可继续通过减少拍照分辨率优化`,
            duration: 3000
          });
        }
      } else {
        this.multiResult = undefined;
        this.result = await recognizeImage(this.previewUri, this.forceInvert);
        if (this.result.elapsedMs > 500) {
          promptAction.showToast({
            message: `识别完成，但耗时 ${this.result.elapsedMs} ms，超过 0.5 秒目标`,
            duration: 3000
          });
        }
      }
    } catch (error) {
      this.showError(error as Error);
    } finally {
      this.isRecognizing = false;
    }
  }

  /** 单字模式 Top5 人工纠错。 */
  private acceptCandidate(candidate: RecognitionCandidate): void {
    if (!this.result || this.result.decision === 'NO_HANDWRITING') return;

    const current: RecognitionResult = this.result;
    this.result = {
      text: candidate.text,
      confidence: candidate.confidence,
      elapsedMs: current.elapsedMs,
      candidates: current.candidates,
      confidenceGap: current.confidenceGap,
      isReliable: true,
      enhanced: current.enhanced,
      decision: 'MANUAL_CORRECTED',
      message: '已从 Top5 候选结果中人工确认该汉字',
      manuallyCorrected: true,
    };
    promptAction.showToast({ message: `已修正为“${candidate.text}”`, duration: 1500 });
  }

  /**
   * 多字模式逐字纠错：只修改被点击的字符，再重新聚合整串文本和可靠性统计。
   */
  private acceptMultiCandidate(charIndex: number, candidate: RecognitionCandidate): void {
    if (!this.multiResult || charIndex < 0 || charIndex >= this.multiResult.characters.length) return;

    const current: MultiRecognitionResult = this.multiResult;
    const updatedCharacters: MultiCharacterResult[] = [];
    let text: string = '';
    let confidenceSum: number = 0;
    let reliableCount: number = 0;
    let uncertainCount: number = 0;

    for (let i = 0; i < current.characters.length; i++) {
      const oldItem: MultiCharacterResult = current.characters[i];
      let newItem: MultiCharacterResult = oldItem;
      if (i === charIndex) {
        newItem = {
          index: oldItem.index,
          text: candidate.text,
          confidence: candidate.confidence,
          candidates: oldItem.candidates,
          confidenceGap: oldItem.confidenceGap,
          isReliable: true,
          enhanced: oldItem.enhanced,
          decision: 'MANUAL_CORRECTED',
          message: '已从该字符 Top5 候选中人工确认',
          manuallyCorrected: true,
          box: oldItem.box,
        };
      }
      updatedCharacters.push(newItem);
      text += newItem.text.length > 0 ? newItem.text : '□';
      confidenceSum += newItem.confidence;
      if (newItem.isReliable || newItem.decision === 'MANUAL_CORRECTED') {
        reliableCount++;
      } else {
        uncertainCount++;
      }
    }

    const allReliable: boolean = reliableCount === updatedCharacters.length && updatedCharacters.length > 0;
    this.multiResult = {
      text: text,
      elapsedMs: current.elapsedMs,
      characters: updatedCharacters,
      charCount: current.charCount,
      reliableCount: reliableCount,
      uncertainCount: uncertainCount,
      averageConfidence: confidenceSum / Math.max(1, updatedCharacters.length),
      layout: current.layout,
      decision: allReliable ? 'RELIABLE' : 'UNCERTAIN',
      message: allReliable
        ? '所有字符均已获得稳定结果或人工确认'
        : `仍有 ${uncertainCount} 个字符建议复核`,
    };
    promptAction.showToast({ message: `第 ${charIndex + 1} 字已修正为“${candidate.text}”`, duration: 1500 });
  }

  private login(): void {
    if (!this.account.trim() || !this.password.trim()) {
      this.showError('请输入账号和密码。');
      return;
    }
    this.errorMessage = '';
    this.isLoggedIn = true;
  }

  private setRecognitionMode(mode: string): void {
    this.recognitionMode = mode;
    this.resetRecognitionResults();
  }

  @Builder
  private ModeSelector() {
    Column({ space: 10 }) {
      Row({ space: 10 }) {
        Button('单字识别')
          .layoutWeight(1)
          .height(42)
          .fontSize(15)
          .fontColor(this.recognitionMode === 'SINGLE' ? Color.White : '#176BFB')
          .backgroundColor(this.recognitionMode === 'SINGLE' ? '#176BFB' : '#EEF4FF')
          .onClick(() => this.setRecognitionMode('SINGLE'))
        Button('多字连续识别')
          .layoutWeight(1)
          .height(42)
          .fontSize(15)
          .fontColor(this.recognitionMode === 'MULTI' ? Color.White : '#176BFB')
          .backgroundColor(this.recognitionMode === 'MULTI' ? '#176BFB' : '#EEF4FF')
          .onClick(() => this.setRecognitionMode('MULTI'))
      }.width('100%')

      if (this.recognitionMode === 'MULTI') {
        Column({ space: 8 }) {
          Row() {
            Text('书写方向').fontSize(14).fontColor('#4E5969')
            Blank()
            Text('自动不稳定时可手动指定').fontSize(12).fontColor('#86909C')
          }.width('100%')

          Row({ space: 8 }) {
            Button('自动')
              .layoutWeight(1).height(36).fontSize(13)
              .fontColor(this.multiLayout === 'AUTO' ? '#176BFB' : '#4E5969')
              .backgroundColor(this.multiLayout === 'AUTO' ? '#E8F3FF' : '#F2F3F5')
              .onClick(() => this.multiLayout = 'AUTO')
            Button('横排')
              .layoutWeight(1).height(36).fontSize(13)
              .fontColor(this.multiLayout === 'HORIZONTAL' ? '#176BFB' : '#4E5969')
              .backgroundColor(this.multiLayout === 'HORIZONTAL' ? '#E8F3FF' : '#F2F3F5')
              .onClick(() => this.multiLayout = 'HORIZONTAL')
            Button('竖排')
              .layoutWeight(1).height(36).fontSize(13)
              .fontColor(this.multiLayout === 'VERTICAL' ? '#176BFB' : '#4E5969')
              .backgroundColor(this.multiLayout === 'VERTICAL' ? '#E8F3FF' : '#F2F3F5')
              .onClick(() => this.multiLayout = 'VERTICAL')
          }.width('100%')
        }
        .width('100%')
        .padding(12)
        .backgroundColor(Color.White)
        .borderRadius(12)
      }
    }.width('100%')
  }

  @Builder
  private ResultPanel(result: RecognitionResult) {
    Column({ space: 10 }) {
      Row() {
        Text('识别结果').fontSize(16).fontWeight(FontWeight.Medium).fontColor('#1D2129')
        Blank()
        if (result.decision === 'MANUAL_CORRECTED') {
          Text('已人工确认').fontSize(12).fontColor('#00A870').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#E8FFEA').borderRadius(10)
        } else if (result.decision === 'NO_HANDWRITING') {
          Text('已拒识').fontSize(12).fontColor('#F53F3F').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#FFECE8').borderRadius(10)
        } else if (result.isReliable) {
          Text('结果较可信').fontSize(12).fontColor('#00A870').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#E8FFEA').borderRadius(10)
        } else {
          Text('建议复核').fontSize(12).fontColor('#F77234').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#FFF3E8').borderRadius(10)
        }
      }.width('100%')

      if (result.decision === 'NO_HANDWRITING') {
        Text('未检测到有效汉字').fontSize(26).fontWeight(FontWeight.Bold).fontColor('#F53F3F').margin({ top: 6, bottom: 6 })
      } else {
        Text(result.text).fontSize(52).fontWeight(FontWeight.Bold).fontColor('#176BFB')
      }

      Row({ space: 20 }) {
        Text(`置信度 ${(result.confidence * 100).toFixed(2)}%`).fontSize(14).fontColor('#4E5969')
        if (result.decision !== 'NO_HANDWRITING') {
          Text(`候选差距 ${(result.confidenceGap * 100).toFixed(2)}%`).fontSize(14).fontColor('#4E5969')
        }
      }

      Row({ space: 12 }) {
        Text(`耗时 ${result.elapsedMs} ms`).fontSize(14).fontColor(result.elapsedMs <= 500 ? '#00A870' : '#F53F3F')
        if (result.enhanced) {
          Text('自适应增强已启用').fontSize(12).fontColor('#176BFB').padding({ left: 8, right: 8, top: 3, bottom: 3 }).backgroundColor('#EEF4FF').borderRadius(9)
        }
      }

      Text(result.message).width('100%').fontSize(13).fontColor('#86909C').lineHeight(20)

      if (result.candidates.length > 0) {
        Divider().color('#E5E6EB')
        Row() {
          Text('Top5 候选').fontSize(14).fontWeight(FontWeight.Medium).fontColor('#1D2129')
          Blank()
          Text('点击候选字可纠正').fontSize(12).fontColor('#86909C')
        }.width('100%')

        ForEach(result.candidates, (item: RecognitionCandidate, index: number) => {
          Row() {
            Text(`${index + 1}. ${item.text}`).fontSize(16).fontColor('#1D2129')
            Blank()
            Text(`${(item.confidence * 100).toFixed(2)}%`).fontSize(14).fontColor('#4E5969')
          }
          .width('100%')
          .padding({ left: 8, right: 8, top: 8, bottom: 8 })
          .backgroundColor(result.text === item.text ? '#F2F7FF' : '#FFFFFF')
          .borderRadius(8)
          .onClick(() => this.acceptCandidate(item))
        }, (item: RecognitionCandidate) => item.text)
      }
    }.width('100%').padding(20).backgroundColor(Color.White).borderRadius(16)
  }

  @Builder
  private MultiResultPanel(result: MultiRecognitionResult) {
    Column({ space: 12 }) {
      Row() {
        Text('多字识别结果').fontSize(16).fontWeight(FontWeight.Medium).fontColor('#1D2129')
        Blank()
        if (result.decision === 'NO_HANDWRITING') {
          Text('未检测到文字').fontSize(12).fontColor('#F53F3F').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#FFECE8').borderRadius(10)
        } else if (result.uncertainCount === 0) {
          Text('全部可信').fontSize(12).fontColor('#00A870').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#E8FFEA').borderRadius(10)
        } else {
          Text(`${result.uncertainCount} 字待复核`).fontSize(12).fontColor('#F77234').padding({ left: 9, right: 9, top: 4, bottom: 4 }).backgroundColor('#FFF3E8').borderRadius(10)
        }
      }.width('100%')

      if (result.charCount === 0) {
        Text('未检测到可分割的手写文字').fontSize(22).fontWeight(FontWeight.Bold).fontColor('#F53F3F')
      } else {
        Text(result.text).fontSize(38).fontWeight(FontWeight.Bold).fontColor('#176BFB').width('100%')
      }

      Row({ space: 14 }) {
        Text(`字符数 ${result.charCount}`).fontSize(13).fontColor('#4E5969')
        Text(`平均置信度 ${(result.averageConfidence * 100).toFixed(2)}%`).fontSize(13).fontColor('#4E5969')
      }.width('100%')

      Row({ space: 14 }) {
        Text(`布局 ${result.layout === 'VERTICAL' ? '竖排' : '横排'}`).fontSize(13).fontColor('#4E5969')
        Text(`可信 ${result.reliableCount}`).fontSize(13).fontColor('#00A870')
        Text(`待复核 ${result.uncertainCount}`).fontSize(13).fontColor(result.uncertainCount > 0 ? '#F77234' : '#86909C')
        Text(`耗时 ${result.elapsedMs} ms`).fontSize(13).fontColor('#4E5969')
      }.width('100%')

      Text(result.message).width('100%').fontSize(13).fontColor('#86909C').lineHeight(20)

      if (result.characters.length > 0) {
        Divider().color('#E5E6EB')
        Text('逐字结果与纠错').width('100%').fontSize(14).fontWeight(FontWeight.Medium).fontColor('#1D2129')

        ForEach(result.characters, (item: MultiCharacterResult) => {
          Column({ space: 8 }) {
            Row() {
              Text(`第 ${item.index + 1} 字`).fontSize(14).fontWeight(FontWeight.Medium).fontColor('#4E5969')
              Text(item.text.length > 0 ? item.text : '□').fontSize(28).fontWeight(FontWeight.Bold).fontColor('#176BFB').margin({ left: 12 })
              Blank()
              if (item.decision === 'MANUAL_CORRECTED') {
                Text('人工确认').fontSize(11).fontColor('#00A870')
              } else if (item.isReliable) {
                Text('可信').fontSize(11).fontColor('#00A870')
              } else {
                Text('待复核').fontSize(11).fontColor('#F77234')
              }
            }.width('100%')

            Row({ space: 12 }) {
              Text(`${(item.confidence * 100).toFixed(2)}%`).fontSize(12).fontColor('#4E5969')
              Text(`框 ${item.box.x},${item.box.y} ${item.box.width}×${item.box.height}`).fontSize(11).fontColor('#86909C')
              if (item.enhanced) {
                Text('增强').fontSize(11).fontColor('#176BFB')
              }
            }.width('100%')

            if (item.candidates.length > 0) {
              Row({ space: 6 }) {
                ForEach(item.candidates, (candidate: RecognitionCandidate, candidateIndex: number) => {
                  Button(`${candidateIndex + 1}.${candidate.text}`)
                    .layoutWeight(1)
                    .height(34)
                    .fontSize(12)
                    .fontColor(item.text === candidate.text ? '#176BFB' : '#4E5969')
                    .backgroundColor(item.text === candidate.text ? '#E8F3FF' : '#F2F3F5')
                    .onClick(() => this.acceptMultiCandidate(item.index, candidate))
                }, (candidate: RecognitionCandidate, candidateIndex: number) => `${item.index}_${candidateIndex}_${candidate.text}`)
              }.width('100%')
            }
          }
          .width('100%')
          .padding(12)
          .backgroundColor('#F7F9FC')
          .borderRadius(12)
        }, (item: MultiCharacterResult) => item.index.toString())
      }
    }.width('100%').padding(18).backgroundColor(Color.White).borderRadius(16)
  }

  build() {
    if (!this.isLoggedIn) {
      Column({ space: 18 }) {
        Text('手写汉字识别').fontSize(30).fontWeight(FontWeight.Bold).fontColor('#1D2129')
        Text('登录后开始识别手写汉字').fontSize(15).fontColor('#86909C')
        TextInput({ placeholder: '账号', text: this.account }).width('100%').height(50).backgroundColor(Color.White).borderRadius(12).onChange((value: string) => this.account = value)
        TextInput({ placeholder: '密码', text: this.password }).width('100%').height(50).type(InputType.Password).backgroundColor(Color.White).borderRadius(12).onChange((value: string) => this.password = value)
        Button('登录').width('100%').height(50).fontSize(17).backgroundColor('#176BFB').onClick(() => this.login())
        Text('演示版：输入任意非空账号与密码即可进入').fontSize(13).fontColor('#86909C')
        if (this.errorMessage) {
          Text(this.errorMessage).width('100%').fontSize(14).fontColor('#D91D1D').padding(14).backgroundColor('#FFF2F0').borderRadius(12)
        }
      }.width('100%').height('100%').justifyContent(FlexAlign.Center).padding(28).backgroundColor('#F7F9FC')
    } else {
      Column() {
        Row() {
          Column({ space: 4 }) {
            Text('手写汉字识别').fontSize(26).fontWeight(FontWeight.Bold).fontColor('#1D2129')
            Text('灰底/光照归一化 + 单字增强 + 多字分割 + Top5 纠错').fontSize(14).fontColor('#86909C')
          }.alignItems(HorizontalAlign.Start)
          Blank()
          Text('退出').fontSize(13).fontColor('#176BFB').padding({ left: 10, right: 10, top: 5, bottom: 5 }).backgroundColor('#EEF4FF').borderRadius(12).onClick(() => this.isLoggedIn = false)
        }.width('100%').padding({ left: 20, right: 20, top: 22, bottom: 16 })

        Scroll() {
          Column({ space: 16 }) {
            this.ModeSelector()

            if (this.previewUri) {
              Image(this.previewUri).width('100%').height(260).objectFit(ImageFit.Contain).backgroundColor('#F2F3F5').borderRadius(16)
            } else {
              Column({ space: 10 }) {
                Text('＋').fontSize(48).fontColor('#176BFB')
                Text('暂未选择图片').fontSize(16).fontColor('#4E5969')
                Text(this.recognitionMode === 'MULTI'
                  ? '多字模式建议 2–12 个汉字保持同一行或同一列、字间留有间距，避免笔画互相粘连'
                  : '单字建议居中且完整，背景尽量纯净；系统会自动判断极性并处理困难样本')
                  .fontSize(13).fontColor('#86909C').textAlign(TextAlign.Center).padding({ left: 18, right: 18 })
              }.width('100%').height(260).justifyContent(FlexAlign.Center).backgroundColor('#F2F3F5').borderRadius(16)
            }

            Row({ space: 12 }) {
              Button('拍照').layoutWeight(1).height(48).fontSize(16).backgroundColor('#EEF4FF').fontColor('#176BFB').onClick(() => this.takePhoto())
              Button('从相册选择').layoutWeight(1).height(48).fontSize(16).backgroundColor('#EEF4FF').fontColor('#176BFB').onClick(() => this.chooseImage())
            }

            Row() {
              Text('手动反色').fontSize(15).fontColor('#4E5969')
              Text('仅在自动极性判断异常时开启').fontSize(12).fontColor('#C9CDD4').margin({ left: 8 })
              Blank()
              Toggle({ type: ToggleType.Switch, isOn: this.forceInvert })
                .selectedColor('#176BFB')
                .onChange((isOn: boolean) => this.forceInvert = isOn)
            }.width('100%').height(44).padding({ left: 16, right: 16 }).backgroundColor(Color.White).borderRadius(12)

            if (!this.isRecognizerReady && !this.errorMessage) {
              Row({ space: 8 }) {
                LoadingProgress().width(18).height(18).color('#176BFB')
                Text('正在初始化端侧模型…').fontSize(13).fontColor('#86909C')
              }.width('100%').justifyContent(FlexAlign.Center)
            }

            Button(this.isRecognizing
              ? '正在识别…'
              : (this.recognitionMode === 'MULTI' ? '开始多字识别' : '开始单字识别'))
              .width('100%').height(50).fontSize(17).fontWeight(FontWeight.Medium)
              .enabled(!!this.previewUri && !this.isRecognizing && this.isRecognizerReady).backgroundColor('#176BFB').onClick(() => this.recognize())

            if (this.isRecognizing) {
              Row({ space: 12 }) {
                LoadingProgress().width(24).height(24).color('#176BFB')
                Text(this.recognitionMode === 'MULTI'
                  ? '正在检测字符区域、排序并逐字推理…'
                  : '模型推理中，困难样本可能自动进行多视图复核…')
                  .fontSize(14).fontColor('#4E5969')
              }.padding(16).width('100%').justifyContent(FlexAlign.Center)
            }

            if (this.result) {
              this.ResultPanel(this.result)
            }
            if (this.multiResult) {
              this.MultiResultPanel(this.multiResult)
            }
            if (this.errorMessage) {
              Text(this.errorMessage).width('100%').fontSize(14).fontColor('#D91D1D').padding(14).backgroundColor('#FFF2F0').borderRadius(12)
            }
          }.padding({ left: 20, right: 20, bottom: 28 })
        }.layoutWeight(1)
      }.width('100%').height('100%').backgroundColor('#F7F9FC')
    }
  }
}
