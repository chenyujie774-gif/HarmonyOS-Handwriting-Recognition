// entry/src/main/ets/recognizer/ImagePreprocessor.ets

/**
 * 手写汉字图像预处理器。
 *
 * 核心目标：优先与训练端 src/hwdb_recognizer/preprocessing.py 保持一致，
 * 同时针对灰色纸张、阴影、桌面纹理、亮度渐变等真实拍摄场景增加
 * “局部背景估计 + 墨迹对比度重建”的照片鲁棒通道。
 *
 * 训练一致主流程：
 *   1. RGBA_8888 -> 灰度
 *   2. 取四边像素中位数判断极性（与 Python 训练代码一致）
 *   3. 统一为“黑字白底”的 working 图
 *   4. 使用 crop_threshold=245 仅定位文字边界，不把输入硬二值化
 *   5. 裁剪后执行 255-working，得到“白字黑底”的灰度笔画
 *   6. 等比缩放到 contentSize（默认 56）
 *   7. 居中填充到 64x64
 *   8. 使用训练集 mean/std 归一化
 *
 * 注意：
 * 1. 旧版本把 Otsu 二值结果直接送入模型，会丢失训练样本中的灰度、抗锯齿和细笔画信息。
 * 2. 仅使用固定 crop_threshold=245 也只适合接近白色的 GNT 纸面；灰色卡纸会导致整张背景被当成前景。
 * 3. 照片鲁棒通道不会把原始灰底直接送入网络，而是先估计局部背景，再重建“白色墨迹/黑色背景”。
 */

export interface PreprocessDiagnostics {
  hasContent: boolean;
  borderMedian: number;
  cropThreshold: number;
  foregroundRatio: number;
  bboxFillRatio: number;
  contentSize: number;
  adaptiveMask: boolean;
}

export interface PreprocessOutput {
  data: Float32Array;
  diagnostics: PreprocessDiagnostics;
}

interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface ScaleResult {
  data: Uint8Array;
  width: number;
  height: number;
}

interface GrayImage {
  data: Uint8Array;
  width: number;
  height: number;
}

export class ImagePreprocessor {
  private static readonly INPUT_SIZE: number = 64;
  private static readonly DEFAULT_CONTENT_SIZE: number = 56;
  private static readonly TRAIN_CROP_THRESHOLD: number = 245;
  private static readonly MEAN: number = 0.07463498751899353;
  private static readonly STD: number = 0.17086349011941812;
  private static readonly BG_VALUE: number = 0;

  /**
   * 兼容旧调用：默认严格使用训练端参数。
   */
  static preprocess(
    rgbaPixels: Uint8Array,
    width: number,
    height: number,
    forceInvert: boolean = false
  ): Float32Array {
    return ImagePreprocessor.preprocessDetailed(
      rgbaPixels,
      width,
      height,
      forceInvert,
      ImagePreprocessor.DEFAULT_CONTENT_SIZE,
      false
    ).data;
  }

  /**
   * 详细预处理接口。
   * @param contentSize 文字长边目标尺寸；训练端默认 56。难例重试可使用轻微多尺度。
   * @param adaptiveMask true 时只对“裁剪定位掩膜”使用自适应阈值，灰度笔画本身仍完整保留。
   */
  static preprocessDetailed(
    rgbaPixels: Uint8Array,
    width: number,
    height: number,
    forceInvert: boolean = false,
    contentSize: number = 56,
    adaptiveMask: boolean = false
  ): PreprocessOutput {
    ImagePreprocessor.validateInput(rgbaPixels, width, height, contentSize);

    const expectedOutputLen: number = ImagePreprocessor.INPUT_SIZE * ImagePreprocessor.INPUT_SIZE;

    // 64x64 分类模型不需要在 3000~8000 像素原图上重复做逐像素处理。
    // 先把分析长边限制到 1024；对正常手机笔迹不会改变字符结构，但可显著降低端侧耗时。
    const grayImage: GrayImage = ImagePreprocessor.toGrayscaleForAnalysis(
      rgbaPixels, width, height, 1024
    );
    const gray: Uint8Array = grayImage.data;
    const analysisWidth: number = grayImage.width;
    const analysisHeight: number = grayImage.height;

    // 与训练端相同：用四条边界像素的中位数判断背景明暗。
    const borderMedian: number = ImagePreprocessor.calculateBorderMedian(
      gray, analysisWidth, analysisHeight
    );
    let lightBackground: boolean = borderMedian >= 127.0;
    if (forceInvert) {
      lightBackground = !lightBackground;
    }

    // working 统一成“黑字白底”，后续裁剪逻辑和训练端一致。
    const working: Uint8Array = lightBackground ? gray : ImagePreprocessor.invert(gray);

    let cropThreshold: number = ImagePreprocessor.TRAIN_CROP_THRESHOLD;
    if (adaptiveMask) {
      // 仅对手机实拍难例使用。保留训练阈值作为上限，避免把纸张阴影整块当成笔画。
      const otsu: number = ImagePreprocessor.otsuThreshold(working);
      cropThreshold = Math.min(
        ImagePreprocessor.TRAIN_CROP_THRESHOLD,
        Math.max(32, otsu + 24)
      );
    }

    const mask: Uint8Array = ImagePreprocessor.buildForegroundMask(working, cropThreshold);
    const foregroundCount: number = ImagePreprocessor.countForeground(mask);
    const foregroundRatio: number = foregroundCount / mask.length;
    const bbox: BBox | null = ImagePreprocessor.findBoundingBox(
      mask, analysisWidth, analysisHeight
    );

    if (bbox === null) {
      const emptyDiagnostics: PreprocessDiagnostics = {
        hasContent: false,
        borderMedian: borderMedian,
        cropThreshold: cropThreshold,
        foregroundRatio: foregroundRatio,
        bboxFillRatio: 0,
        contentSize: contentSize,
        adaptiveMask: adaptiveMask,
      };
      return {
        data: new Float32Array(expectedOutputLen),
        diagnostics: emptyDiagnostics,
      };
    }

    const bboxFillRatio: number = (bbox.w * bbox.h) / (analysisWidth * analysisHeight);

    // 训练端 crop 的是 working 灰度图，不是二值 mask。
    const croppedWorking: Uint8Array = ImagePreprocessor.crop(working, analysisWidth, bbox);
    const whiteStrokeCrop: Uint8Array = ImagePreprocessor.invert(croppedWorking);

    const scaled: ScaleResult = ImagePreprocessor.scaleProportional(
      whiteStrokeCrop,
      bbox.w,
      bbox.h,
      contentSize
    );

    const padded: Uint8Array = ImagePreprocessor.centerPad(
      scaled.data,
      scaled.width,
      scaled.height,
      ImagePreprocessor.INPUT_SIZE,
      ImagePreprocessor.INPUT_SIZE,
      ImagePreprocessor.BG_VALUE
    );

    const normalized: Float32Array = ImagePreprocessor.normalize(padded, expectedOutputLen);
    const diagnostics: PreprocessDiagnostics = {
      hasContent: true,
      borderMedian: borderMedian,
      cropThreshold: cropThreshold,
      foregroundRatio: foregroundRatio,
      bboxFillRatio: bboxFillRatio,
      contentSize: contentSize,
      adaptiveMask: adaptiveMask,
    };

    console.info(
      '[ImagePreprocessor] mode=' + (adaptiveMask ? 'adaptive' : 'train-aligned') +
      ', borderMedian=' + borderMedian.toFixed(1) +
      ', threshold=' + cropThreshold +
      ', fgRatio=' + foregroundRatio.toFixed(4) +
      ', bboxFill=' + bboxFillRatio.toFixed(4) +
      ', contentSize=' + contentSize
    );

    return {
      data: normalized,
      diagnostics: diagnostics,
    };
  }

  /**
   * 手机实拍鲁棒预处理。
   *
   * 适用场景：灰卡纸、米黄色纸、桌面、阴影、渐变光照、纸张纹理。
   * 与训练一致通道的区别是：先通过局部均值估计背景，再计算“背景-像素”的墨迹对比度，
   * 从而把非白色纸面压回接近 0，只保留深色手写笔迹为高亮灰度。
   *
   * 该通道只在训练一致通道检测到明显背景失配或低置信度时由识别器调用。
   */
  static preprocessPhotoRobust(
    rgbaPixels: Uint8Array,
    width: number,
    height: number,
    forceInvert: boolean = false,
    contentSize: number = 56
  ): PreprocessOutput {
    ImagePreprocessor.validateInput(rgbaPixels, width, height, contentSize);
    const expectedOutputLen: number = ImagePreprocessor.INPUT_SIZE * ImagePreprocessor.INPUT_SIZE;

    // 局部背景估计在 512 像素长边上已足够稳定；避免大图积分图带来的额外开销。
    const grayImage: GrayImage = ImagePreprocessor.toGrayscaleForAnalysis(
      rgbaPixels, width, height, 512
    );
    const gray: Uint8Array = grayImage.data;
    const w: number = grayImage.width;
    const h: number = grayImage.height;
    const borderMedian: number = ImagePreprocessor.calculateBorderMedian(gray, w, h);

    let lightBackground: boolean = borderMedian >= 127.0;
    if (forceInvert) {
      lightBackground = !lightBackground;
    }
    // working 始终保持“深色字/较亮背景”。
    const working: Uint8Array = lightBackground ? gray : ImagePreprocessor.invert(gray);

    const radius: number = Math.max(
      5,
      Math.min(28, Math.round(Math.min(w, h) * 0.06))
    );
    const contrast: Uint8Array = ImagePreprocessor.localInkContrast(working, w, h, radius);
    const contrastHistogram: number[] = ImagePreprocessor.histogram256(contrast);

    // P90 主要描述纸张纹理/光照残差；真正黑色笔迹一般落在更高对比度尾部。
    // 加 3 个灰度级作为噪声余量，避免灰纸纹理进入字符框。
    const p90: number = ImagePreprocessor.histogramPercentile(
      contrastHistogram, contrast.length, 0.90
    );
    const p995: number = ImagePreprocessor.histogramPercentile(
      contrastHistogram, contrast.length, 0.995
    );
    const contrastThreshold: number = Math.max(10, Math.min(80, p90 + 3));
    const contrastHigh: number = Math.max(contrastThreshold + 24, p995);

    // 整幅图局部对比度极低，说明没有稳定墨迹。
    if (contrastHigh <= contrastThreshold + 24 && p995 < 10) {
      return {
        data: new Float32Array(expectedOutputLen),
        diagnostics: {
          hasContent: false,
          borderMedian: borderMedian,
          cropThreshold: contrastThreshold,
          foregroundRatio: 0,
          bboxFillRatio: 0,
          contentSize: contentSize,
          adaptiveMask: true,
        },
      };
    }

    const strokeMap: Uint8Array = new Uint8Array(contrast.length);
    const denom: number = Math.max(1, contrastHigh - contrastThreshold);
    for (let i = 0; i < contrast.length; i++) {
      const value: number = contrast[i];
      if (value <= contrastThreshold) {
        strokeMap[i] = 0;
      } else {
        strokeMap[i] = Math.round(
          Math.max(0, Math.min(255, (value - contrastThreshold) * 255 / denom))
        );
      }
    }

    // 过滤灰卡边框、桌面轮廓及孤立纹理。
    const cleanedStroke: Uint8Array = ImagePreprocessor.keepInkComponents(
      strokeMap, w, h, 24
    );
    const mask: Uint8Array = new Uint8Array(cleanedStroke.length);
    let foregroundCount: number = 0;
    for (let i = 0; i < cleanedStroke.length; i++) {
      if (cleanedStroke[i] > 0) {
        mask[i] = 1;
        foregroundCount++;
      }
    }
    const foregroundRatio: number = foregroundCount / Math.max(1, mask.length);
    const bbox: BBox | null = ImagePreprocessor.findBoundingBox(mask, w, h);

    if (bbox === null || foregroundCount < 3) {
      return {
        data: new Float32Array(expectedOutputLen),
        diagnostics: {
          hasContent: false,
          borderMedian: borderMedian,
          cropThreshold: contrastThreshold,
          foregroundRatio: foregroundRatio,
          bboxFillRatio: 0,
          contentSize: contentSize,
          adaptiveMask: true,
        },
      };
    }

    const bboxFillRatio: number = (bbox.w * bbox.h) / (w * h);
    const strokeCrop: Uint8Array = ImagePreprocessor.crop(cleanedStroke, w, bbox);
    const scaled: ScaleResult = ImagePreprocessor.scaleProportional(
      strokeCrop, bbox.w, bbox.h, contentSize
    );
    const padded: Uint8Array = ImagePreprocessor.centerPad(
      scaled.data,
      scaled.width,
      scaled.height,
      ImagePreprocessor.INPUT_SIZE,
      ImagePreprocessor.INPUT_SIZE,
      ImagePreprocessor.BG_VALUE
    );

    console.info(
      '[ImagePreprocessor] mode=photo-robust' +
      ', borderMedian=' + borderMedian.toFixed(1) +
      ', localRadius=' + radius +
      ', contrastThreshold=' + contrastThreshold +
      ', contrastHigh=' + contrastHigh +
      ', fgRatio=' + foregroundRatio.toFixed(4) +
      ', bboxFill=' + bboxFillRatio.toFixed(4) +
      ', contentSize=' + contentSize
    );

    return {
      data: ImagePreprocessor.normalize(padded, expectedOutputLen),
      diagnostics: {
        hasContent: true,
        borderMedian: borderMedian,
        cropThreshold: contrastThreshold,
        foregroundRatio: foregroundRatio,
        bboxFillRatio: bboxFillRatio,
        contentSize: contentSize,
        adaptiveMask: true,
      },
    };
  }

  private static validateInput(
    rgbaPixels: Uint8Array,
    width: number,
    height: number,
    contentSize: number
  ): void {
    if (width <= 0 || height <= 0) {
      throw new Error('Invalid image size: ' + width + 'x' + height);
    }
    if (rgbaPixels.length < width * height * 4) {
      throw new Error(
        'RGBA buffer too small: ' + rgbaPixels.length + ' < ' + (width * height * 4)
      );
    }
    if (contentSize <= 0 || contentSize > ImagePreprocessor.INPUT_SIZE) {
      throw new Error('Invalid contentSize: ' + contentSize);
    }
  }

  /** RGBA_8888 -> grayscale，等价于常用 BT.601 灰度转换。 */
  private static toGrayscale(rgba: Uint8Array, width: number, height: number): Uint8Array {
    const gray: Uint8Array = new Uint8Array(width * height);
    for (let i = 0; i < width * height; i++) {
      const idx: number = i * 4;
      const r: number = rgba[idx];
      const g: number = rgba[idx + 1];
      const b: number = rgba[idx + 2];
      gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    }
    return gray;
  }

  /**
   * 大图直接按目标网格取样并完成灰度化，避免先生成完整灰度图再缩放。
   * 识别网络最终只有 64x64，因此 512/1024 的分析分辨率足以保留手机手写笔迹。
   */
  private static toGrayscaleForAnalysis(
    rgba: Uint8Array,
    width: number,
    height: number,
    maxLongSide: number
  ): GrayImage {
    const longSide: number = Math.max(width, height);
    if (longSide <= maxLongSide) {
      return {
        data: ImagePreprocessor.toGrayscale(rgba, width, height),
        width: width,
        height: height,
      };
    }

    const scale: number = maxLongSide / longSide;
    const dstW: number = Math.max(1, Math.round(width * scale));
    const dstH: number = Math.max(1, Math.round(height * scale));
    const gray: Uint8Array = new Uint8Array(dstW * dstH);
    const xRatio: number = width / dstW;
    const yRatio: number = height / dstH;

    for (let y = 0; y < dstH; y++) {
      const sy: number = Math.max(
        0,
        Math.min(height - 1, Math.floor((y + 0.5) * yRatio))
      );
      for (let x = 0; x < dstW; x++) {
        const sx: number = Math.max(
          0,
          Math.min(width - 1, Math.floor((x + 0.5) * xRatio))
        );
        const idx: number = (sy * width + sx) * 4;
        gray[y * dstW + x] = Math.round(
          0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2]
        );
      }
    }
    return { data: gray, width: dstW, height: dstH };
  }

  /**
   * O(N) 积分图局部均值：contrast = max(localMean - pixel, 0)。
   * 慢变化的灰纸/阴影会被抵消，快速变暗的墨迹被保留下来。
   */
  private static localInkContrast(
    working: Uint8Array,
    width: number,
    height: number,
    radius: number
  ): Uint8Array {
    const stride: number = width + 1;
    const integral: Float64Array = new Float64Array((width + 1) * (height + 1));

    for (let y = 0; y < height; y++) {
      let rowSum: number = 0;
      const integralRow: number = (y + 1) * stride;
      const previousRow: number = y * stride;
      for (let x = 0; x < width; x++) {
        rowSum += working[y * width + x];
        integral[integralRow + x + 1] = integral[previousRow + x + 1] + rowSum;
      }
    }

    const result: Uint8Array = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      const y0: number = Math.max(0, y - radius);
      const y1: number = Math.min(height - 1, y + radius);
      for (let x = 0; x < width; x++) {
        const x0: number = Math.max(0, x - radius);
        const x1: number = Math.min(width - 1, x + radius);
        const sum: number =
          integral[(y1 + 1) * stride + (x1 + 1)] -
          integral[y0 * stride + (x1 + 1)] -
          integral[(y1 + 1) * stride + x0] +
          integral[y0 * stride + x0];
        const count: number = (x1 - x0 + 1) * (y1 - y0 + 1);
        const localMean: number = sum / count;
        const contrast: number = Math.max(0, localMean - working[y * width + x]);
        result[y * width + x] = Math.round(Math.min(255, contrast));
      }
    }
    return result;
  }

  private static histogram256(data: Uint8Array): number[] {
    const histogram: number[] = new Array<number>(256);
    for (let i = 0; i < 256; i++) histogram[i] = 0;
    for (let i = 0; i < data.length; i++) histogram[data[i]]++;
    return histogram;
  }

  private static histogramPercentile(
    histogram: number[],
    total: number,
    percentile: number
  ): number {
    if (total <= 0) return 0;
    const rank: number = Math.max(
      0,
      Math.min(total - 1, Math.floor((total - 1) * percentile))
    );
    let cumulative: number = 0;
    for (let value = 0; value < 256; value++) {
      cumulative += histogram[value];
      if (cumulative > rank) return value;
    }
    return 255;
  }

  /**
   * 连通域过滤：
   * - 删除极小孤立纹理；
   * - 删除贴边且横跨大部分图像的卡片边缘/桌面轮廓；
   * - 保留汉字内部彼此分离的点、撇、捺等真实部件。
   */
  private static keepInkComponents(
    strokeMap: Uint8Array,
    width: number,
    height: number,
    threshold: number
  ): Uint8Array {
    const total: number = width * height;
    const foreground: Uint8Array = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      foreground[i] = strokeMap[i] >= threshold ? 1 : 0;
    }

    const visited: Uint8Array = new Uint8Array(total);
    const labels: Int32Array = new Int32Array(total);
    const queue: Int32Array = new Int32Array(total);
    const minArea: number = Math.max(3, Math.round(total * 0.0002));
    const edgeMargin: number = Math.max(1, Math.round(Math.min(width, height) * 0.01));

    const areas: number[] = [];
    const minXs: number[] = [];
    const minYs: number[] = [];
    const maxXs: number[] = [];
    const maxYs: number[] = [];
    const broadBorderArtifact: boolean[] = [];

    let componentId: number = 0;
    for (let start = 0; start < total; start++) {
      if (foreground[start] === 0 || visited[start] !== 0) continue;

      let head: number = 0;
      let tail: number = 0;
      queue[tail++] = start;
      visited[start] = 1;
      let minX: number = width;
      let minY: number = height;
      let maxX: number = -1;
      let maxY: number = -1;
      let touchesEdge: boolean = false;

      while (head < tail) {
        const current: number = queue[head++];
        labels[current] = componentId + 1;
        const y: number = Math.floor(current / width);
        const x: number = current - y * width;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (
          x <= edgeMargin || y <= edgeMargin ||
          x >= width - 1 - edgeMargin || y >= height - 1 - edgeMargin
        ) {
          touchesEdge = true;
        }

        const left: number = current - 1;
        const right: number = current + 1;
        const up: number = current - width;
        const down: number = current + width;

        if (x > 0 && foreground[left] !== 0 && visited[left] === 0) {
          visited[left] = 1;
          queue[tail++] = left;
        }
        if (x + 1 < width && foreground[right] !== 0 && visited[right] === 0) {
          visited[right] = 1;
          queue[tail++] = right;
        }
        if (y > 0 && foreground[up] !== 0 && visited[up] === 0) {
          visited[up] = 1;
          queue[tail++] = up;
        }
        if (y + 1 < height && foreground[down] !== 0 && visited[down] === 0) {
          visited[down] = 1;
          queue[tail++] = down;
        }
      }

      const componentWidth: number = maxX - minX + 1;
      const componentHeight: number = maxY - minY + 1;
      const borderArtifact: boolean = touchesEdge && (
        componentWidth > width * 0.60 ||
        componentHeight > height * 0.60 ||
        tail > total * 0.05
      );

      areas.push(tail);
      minXs.push(minX);
      minYs.push(minY);
      maxXs.push(maxX);
      maxYs.push(maxY);
      broadBorderArtifact.push(borderArtifact);
      componentId++;
    }

    // 先找到最主要的墨迹组件，再将相距过远的卡片圆角/桌面碎片排除。
    let mainId: number = -1;
    let mainArea: number = 0;
    for (let i = 0; i < areas.length; i++) {
      if (areas[i] >= minArea && !broadBorderArtifact[i] && areas[i] > mainArea) {
        mainArea = areas[i];
        mainId = i;
      }
    }
    if (mainId < 0) {
      return new Uint8Array(total);
    }

    const mainSpan: number = Math.max(
      maxXs[mainId] - minXs[mainId] + 1,
      maxYs[mainId] - minYs[mainId] + 1
    );
    const clusterDistance: number = Math.max(24, mainSpan * 1.20);
    const keepFlags: boolean[] = new Array<boolean>(areas.length);

    for (let i = 0; i < areas.length; i++) {
      if (areas[i] < minArea || broadBorderArtifact[i]) {
        keepFlags[i] = false;
        continue;
      }

      const dx: number = maxXs[i] < minXs[mainId]
        ? minXs[mainId] - maxXs[i]
        : (maxXs[mainId] < minXs[i] ? minXs[i] - maxXs[mainId] : 0);
      const dy: number = maxYs[i] < minYs[mainId]
        ? minYs[mainId] - maxYs[i]
        : (maxYs[mainId] < minYs[i] ? minYs[i] - maxYs[mainId] : 0);
      const distance: number = Math.sqrt(dx * dx + dy * dy);

      // 汉字偏旁可能是分离连通域：距离足够近，或面积达到主组件 25%，都保留。
      keepFlags[i] = distance <= clusterDistance || areas[i] >= mainArea * 0.25;
    }

    const cleaned: Uint8Array = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      const label: number = labels[i];
      if (label > 0 && keepFlags[label - 1]) {
        cleaned[i] = strokeMap[i];
      }
    }
    return cleaned;
  }

  /** 与训练端 np.median(border) 对齐。 */
  private static calculateBorderMedian(gray: Uint8Array, width: number, height: number): number {
    const histogram: number[] = new Array<number>(256);
    for (let i = 0; i < 256; i++) {
      histogram[i] = 0;
    }

    // Python 训练代码把 top、bottom、left、right 拼接，四个角会重复计数；这里保持一致。
    for (let x = 0; x < width; x++) {
      histogram[gray[x]]++;
      histogram[gray[(height - 1) * width + x]]++;
    }
    for (let y = 0; y < height; y++) {
      histogram[gray[y * width]]++;
      histogram[gray[y * width + width - 1]]++;
    }

    const total: number = width * 2 + height * 2;
    const leftRank: number = Math.floor((total - 1) / 2);
    const rightRank: number = Math.floor(total / 2);
    let cumulative: number = 0;
    let leftValue: number = 0;
    let rightValue: number = 0;
    let leftFound: boolean = false;

    for (let value = 0; value < 256; value++) {
      cumulative += histogram[value];
      if (!leftFound && cumulative > leftRank) {
        leftValue = value;
        leftFound = true;
      }
      if (cumulative > rightRank) {
        rightValue = value;
        break;
      }
    }
    return (leftValue + rightValue) / 2.0;
  }

  private static invert(src: Uint8Array): Uint8Array {
    const dst: Uint8Array = new Uint8Array(src.length);
    for (let i = 0; i < src.length; i++) {
      dst[i] = 255 - src[i];
    }
    return dst;
  }

  /** mask = working < threshold，与训练端严格一致。 */
  private static buildForegroundMask(working: Uint8Array, threshold: number): Uint8Array {
    const mask: Uint8Array = new Uint8Array(working.length);
    for (let i = 0; i < working.length; i++) {
      mask[i] = working[i] < threshold ? 1 : 0;
    }
    return mask;
  }

  private static countForeground(mask: Uint8Array): number {
    let count: number = 0;
    for (let i = 0; i < mask.length; i++) {
      if (mask[i] !== 0) {
        count++;
      }
    }
    return count;
  }

  private static findBoundingBox(mask: Uint8Array, width: number, height: number): BBox | null {
    let minX: number = width;
    let minY: number = height;
    let maxX: number = -1;
    let maxY: number = -1;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (mask[y * width + x] !== 0) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < 0 || maxY < 0) {
      return null;
    }

    return {
      x: minX,
      y: minY,
      w: maxX - minX + 1,
      h: maxY - minY + 1,
    };
  }

  private static crop(src: Uint8Array, srcWidth: number, bbox: BBox): Uint8Array {
    const cropped: Uint8Array = new Uint8Array(bbox.w * bbox.h);
    for (let y = 0; y < bbox.h; y++) {
      for (let x = 0; x < bbox.w; x++) {
        cropped[y * bbox.w + x] = src[(bbox.y + y) * srcWidth + bbox.x + x];
      }
    }
    return cropped;
  }

  private static scaleProportional(
    src: Uint8Array,
    srcW: number,
    srcH: number,
    targetSize: number
  ): ScaleResult {
    const longSide: number = Math.max(srcW, srcH);
    const scale: number = targetSize / longSide;
    const dstW: number = Math.max(1, Math.round(srcW * scale));
    const dstH: number = Math.max(1, Math.round(srcH * scale));

    // 手机照片可能是数千像素。先温和缩到 <=256，可显著降低端侧重采样开销；
    // 最后一段仍用 Lanczos3，尽量接近训练端 PIL.Image.Resampling.LANCZOS。
    let working: Uint8Array = src;
    let workingW: number = srcW;
    let workingH: number = srcH;
    if (longSide > 256) {
      const preScale: number = 256 / longSide;
      const preW: number = Math.max(dstW, Math.round(srcW * preScale));
      const preH: number = Math.max(dstH, Math.round(srcH * preScale));
      working = ImagePreprocessor.bilinearResize(src, srcW, srcH, preW, preH);
      workingW = preW;
      workingH = preH;
    }

    const data: Uint8Array = ImagePreprocessor.lanczosResize(
      working,
      workingW,
      workingH,
      dstW,
      dstH
    );
    return { data: data, width: dstW, height: dstH };
  }

  /** Lanczos3 重采样，保持灰度笔画细节。 */
  private static lanczosResize(
    src: Uint8Array,
    srcW: number,
    srcH: number,
    dstW: number,
    dstH: number
  ): Uint8Array {
    if (srcW === dstW && srcH === dstH) {
      const copy: Uint8Array = new Uint8Array(src.length);
      copy.set(src);
      return copy;
    }

    const dst: Uint8Array = new Uint8Array(dstW * dstH);
    const radius: number = 3;
    const xRatio: number = srcW / dstW;
    const yRatio: number = srcH / dstH;

    for (let y = 0; y < dstH; y++) {
      const sy: number = (y + 0.5) * yRatio - 0.5;
      const yStart: number = Math.floor(sy) - radius + 1;
      const yEnd: number = Math.floor(sy) + radius;

      for (let x = 0; x < dstW; x++) {
        const sx: number = (x + 0.5) * xRatio - 0.5;
        const xStart: number = Math.floor(sx) - radius + 1;
        const xEnd: number = Math.floor(sx) + radius;

        let weightedSum: number = 0;
        let weightSum: number = 0;

        for (let iy = yStart; iy <= yEnd; iy++) {
          const cy: number = Math.max(0, Math.min(srcH - 1, iy));
          const wy: number = ImagePreprocessor.lanczosKernel(sy - iy, radius);
          if (wy === 0) continue;

          for (let ix = xStart; ix <= xEnd; ix++) {
            const cx: number = Math.max(0, Math.min(srcW - 1, ix));
            const wx: number = ImagePreprocessor.lanczosKernel(sx - ix, radius);
            const weight: number = wx * wy;
            if (weight === 0) continue;
            weightedSum += src[cy * srcW + cx] * weight;
            weightSum += weight;
          }
        }

        const value: number = weightSum === 0 ? 0 : weightedSum / weightSum;
        dst[y * dstW + x] = Math.round(Math.max(0, Math.min(255, value)));
      }
    }
    return dst;
  }

  private static lanczosKernel(x: number, radius: number): number {
    const ax: number = Math.abs(x);
    if (ax < 1e-7) return 1;
    if (ax >= radius) return 0;
    const pix: number = Math.PI * x;
    return (Math.sin(pix) / pix) * (Math.sin(pix / radius) / (pix / radius));
  }

  private static bilinearResize(
    src: Uint8Array,
    srcW: number,
    srcH: number,
    dstW: number,
    dstH: number
  ): Uint8Array {
    const dst: Uint8Array = new Uint8Array(dstW * dstH);
    const xRatio: number = srcW / dstW;
    const yRatio: number = srcH / dstH;

    for (let y = 0; y < dstH; y++) {
      for (let x = 0; x < dstW; x++) {
        const sx: number = (x + 0.5) * xRatio - 0.5;
        const sy: number = (y + 0.5) * yRatio - 0.5;
        const x0: number = Math.max(0, Math.floor(sx));
        const y0: number = Math.max(0, Math.floor(sy));
        const x1: number = Math.min(srcW - 1, x0 + 1);
        const y1: number = Math.min(srcH - 1, y0 + 1);
        const dx: number = Math.max(0, Math.min(1, sx - x0));
        const dy: number = Math.max(0, Math.min(1, sy - y0));

        const p00: number = src[y0 * srcW + x0];
        const p01: number = src[y0 * srcW + x1];
        const p10: number = src[y1 * srcW + x0];
        const p11: number = src[y1 * srcW + x1];
        const value: number =
          (1 - dx) * (1 - dy) * p00 +
          dx * (1 - dy) * p01 +
          (1 - dx) * dy * p10 +
          dx * dy * p11;
        dst[y * dstW + x] = Math.round(value);
      }
    }
    return dst;
  }

  private static centerPad(
    src: Uint8Array,
    srcW: number,
    srcH: number,
    dstW: number,
    dstH: number,
    bgValue: number
  ): Uint8Array {
    const dst: Uint8Array = new Uint8Array(dstW * dstH);
    if (bgValue !== 0) {
      for (let i = 0; i < dst.length; i++) {
        dst[i] = bgValue;
      }
    }

    const offsetX: number = Math.floor((dstW - srcW) / 2);
    const offsetY: number = Math.floor((dstH - srcH) / 2);
    for (let y = 0; y < srcH; y++) {
      for (let x = 0; x < srcW; x++) {
        dst[(offsetY + y) * dstW + offsetX + x] = src[y * srcW + x];
      }
    }
    return dst;
  }

  private static normalize(data: Uint8Array, length: number): Float32Array {
    const result: Float32Array = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      result[i] = (data[i] / 255.0 - ImagePreprocessor.MEAN) / ImagePreprocessor.STD;
    }
    return result;
  }

  /** 仅用于难例的裁剪阈值估计；不会把模型输入二值化。 */
  private static otsuThreshold(gray: Uint8Array): number {
    const histogram: number[] = new Array<number>(256);
    for (let i = 0; i < 256; i++) histogram[i] = 0;
    for (let i = 0; i < gray.length; i++) histogram[gray[i]]++;

    const total: number = gray.length;
    let sum: number = 0;
    for (let i = 0; i < 256; i++) sum += i * histogram[i];

    let sumB: number = 0;
    let weightB: number = 0;
    let maxVariance: number = -1;
    let threshold: number = 0;

    for (let t = 0; t < 256; t++) {
      weightB += histogram[t];
      if (weightB === 0) continue;
      const weightF: number = total - weightB;
      if (weightF === 0) break;
      sumB += t * histogram[t];
      const meanB: number = sumB / weightB;
      const meanF: number = (sum - sumB) / weightF;
      const variance: number = weightB * weightF * (meanB - meanF) * (meanB - meanF);
      if (variance > maxVariance) {
        maxVariance = variance;
        threshold = t;
      }
    }
    return threshold;
  }
}
