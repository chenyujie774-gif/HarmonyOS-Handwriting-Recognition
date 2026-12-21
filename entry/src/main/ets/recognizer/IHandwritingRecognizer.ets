// 文件路径：entry/src/main/ets/recognizer/IHandwritingRecognizer.ets
// 说明：定义核心接口，真实版和Mock版都实现这个接口

import { image } from '@kit.ImageKit';

/**
 * 识别结果
 */
export interface RecognitionResult {
  text: string;          // 识别的汉字
  confidence: number;    // 置信度 0~1
}

/**
 * 手写汉字识别器接口
 */
export interface IHandwritingRecognizer {
  /**
   * 初始化识别器
   * 应用启动时调用一次，用于加载模型
   */
  init(): Promise<void>;

  /**
   * 识别手写汉字
   * @param image PixelMap格式的图片数据
   * @returns 识别结果，包含文字和置信度
   */
  recognize(image: image.PixelMap): Promise<RecognitionResult>;

  /**
   * 释放资源
   * 页面销毁时调用
   */
  release(): void;
}