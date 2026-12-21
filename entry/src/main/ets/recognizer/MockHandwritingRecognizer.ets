// 文件路径：entry/src/main/ets/recognizer/MockHandwritingRecognizer.ets
// 说明：Mock版识别器，让4号能提前开发UI

import { image } from '@kit.ImageKit';
import { IHandwritingRecognizer, RecognitionResult } from './IHandwritingRecognizer';
import { RecognitionError, RecognitionErrorCode } from './error_types';

/**
 * Mock版手写汉字识别器
 */
export class MockHandwritingRecognizer implements IHandwritingRecognizer {
  private isInitialized: boolean = false;

  async init(): Promise<void> {
    console.log('[Mock] 开始初始化...');
    await this.sleep(600);
    this.isInitialized = true;
    console.log('[Mock] 初始化完成 ✅');
  }

  async recognize(imagePixelMap: image.PixelMap): Promise<RecognitionResult> {
    if (!this.isInitialized) {
      throw new RecognitionError(
        RecognitionErrorCode.MODEL_NOT_INITIALIZED,
        '请先调用 init() 初始化识别器'
      );
    }

    if (!imagePixelMap) {
      throw new RecognitionError(
        RecognitionErrorCode.IMAGE_PREPROCESS_FAILED,
        '图片数据无效，请重新拍摄'
      );
    }

    console.log('[Mock] 开始识别...');
    await this.sleep(300);

    // 模拟识别结果（随机返回汉字）
    const mockChars = ['汉', '字', '识', '别', '系', '统', '鸿', '蒙', '华', '为'];
    const randomChar = mockChars[Math.floor(Math.random() * mockChars.length)];
    const confidence = 0.92 + Math.random() * 0.07;

    return {
      text: randomChar,
      confidence: Math.round(confidence * 100) / 100,
    };
  }

  release(): void {
    this.isInitialized = false;
    console.log('[Mock] 资源已释放 🔓');
  }

  private sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
  }
}

/**
 * 导出单例，供4号直接使用
 */
export const recognizer = new MockHandwritingRecognizer();