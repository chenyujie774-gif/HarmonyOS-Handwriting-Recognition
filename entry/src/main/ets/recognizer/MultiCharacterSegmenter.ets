// entry/src/main/ets/recognizer/MultiCharacterSegmenter.ets

/**
 * 多字分割器（纯图像算法，不依赖 UI / MindSpore）。
 *
 * 目标：复用现有“单字 3755 类分类模型”，在端侧增加：
 *   整图 -> 文字区域检测 -> 横/竖排判断 -> 投影递归分割 -> 单字框排序
 *
 * 设计原则：
 * 1. 分割只负责找字符框，不改变最终送入模型的灰度笔迹；
 * 2. 大图先缩小到 <= 768；白纸使用 min-pooling 保留细笔画，复杂背景改用平均池化 + 局部对比度；
 * 3. 使用“字符近似方形”先验，仅对明显过宽/过高的区域寻找切分谷值，
 *    避免把“川、三、二”等单字内部空隙直接切成多个字；
 * 4. AUTO 判断失败时允许 UI 手动指定横排/竖排。
 */

export enum MultiTextLayout {
  AUTO = 'AUTO',
  HORIZONTAL = 'HORIZONTAL',
  VERTICAL = 'VERTICAL',
}

export interface CharacterRegion {
  x: number;
  y: number;
  width: number;
  height: number;
  order: number;
  foregroundRatio: number;
}

export interface SegmentationResult {
  regions: CharacterRegion[];
  layout: MultiTextLayout;
  borderMedian: number;
  threshold: number;
  scale: number;
  message: string;
}

interface GrayImage {
  data: Uint8Array;
  width: number;
  height: number;
  scale: number;
}

interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Range1D {
  start: number;
  end: number;
}

interface GapCandidate {
  start: number;
  end: number;
  center: number;
  width: number;
  valley: number;
  score: number;
}

interface ContrastMaskResult {
  mask: Uint8Array;
  threshold: number;
}

export class MultiCharacterSegmenter {
  private static readonly MAX_SEGMENT_DIM: number = 768;
  private static readonly MAX_CHARACTERS: number = 12;

  static segment(
    rgba: Uint8Array,
    width: number,
    height: number,
    preferredLayout: MultiTextLayout = MultiTextLayout.AUTO,
    forceInvert: boolean = false
  ): SegmentationResult {
    MultiCharacterSegmenter.validateInput(rgba, width, height);

    const gray: Uint8Array = MultiCharacterSegmenter.toGrayscale(rgba, width, height);
    const originalBorderMedian: number = MultiCharacterSegmenter.borderMedian(gray, width, height);
    let lightBackground: boolean = originalBorderMedian >= 127;
    if (forceInvert) {
      lightBackground = !lightBackground;
    }

    // working 始终统一为黑字白底；这里只用于定位，不替代单字模型的正式预处理。
    const working: Uint8Array = lightBackground ? gray : MultiCharacterSegmenter.invert(gray);
    let reduced: GrayImage = MultiCharacterSegmenter.downsampleMin(
      working,
      width,
      height,
      MultiCharacterSegmenter.MAX_SEGMENT_DIM
    );

    const reducedBorder: number = MultiCharacterSegmenter.borderMedian(
      reduced.data,
      reduced.width,
      reduced.height
    );
    const otsu: number = MultiCharacterSegmenter.otsuThreshold(reduced.data);

    // 第一阶段仍保留原来的全局阈值，对白纸/扫描图速度最快。
    const thresholdFloor: number = Math.max(48, Math.round(reducedBorder - 86));
    const thresholdOtsu: number = otsu + 22;
    const thresholdCeil: number = Math.max(56, Math.round(reducedBorder - 8));
    let threshold: number = Math.min(
      thresholdCeil,
      Math.max(48, Math.max(thresholdFloor, thresholdOtsu))
    );

    let rawMask: Uint8Array = MultiCharacterSegmenter.buildMask(reduced.data, threshold);
    let mask: Uint8Array = MultiCharacterSegmenter.despeckleMask(
      rawMask, reduced.width, reduced.height
    );
    let globalBox: BBox | null = MultiCharacterSegmenter.findBoundingBox(
      mask, reduced.width, reduced.height
    );

    // 灰色卡纸/阴影会让全局阈值把大半张纸面当成文字。
    // 一旦前景占比或包围框异常，切换到“局部背景-墨迹对比度”分割。
    const initialForegroundRatio: number = MultiCharacterSegmenter.countMask(mask) / Math.max(1, mask.length);
    const initialFillRatio: number = globalBox === null
      ? 0
      : (globalBox.w * globalBox.h) / (reduced.width * reduced.height);
    if (initialForegroundRatio > 0.35 || initialFillRatio > 0.90) {
      const averageReduced: GrayImage = MultiCharacterSegmenter.downsampleAverage(
        working,
        width,
        height,
        MultiCharacterSegmenter.MAX_SEGMENT_DIM
      );
      const robustMaskResult: ContrastMaskResult = MultiCharacterSegmenter.buildLocalContrastMask(
        averageReduced.data,
        averageReduced.width,
        averageReduced.height
      );
      const robustMask: Uint8Array = MultiCharacterSegmenter.despeckleMask(
        robustMaskResult.mask, averageReduced.width, averageReduced.height
      );
      const robustBox: BBox | null = MultiCharacterSegmenter.findBoundingBox(
        robustMask, averageReduced.width, averageReduced.height
      );
      if (robustBox !== null) {
        reduced = averageReduced;
        threshold = robustMaskResult.threshold;
        rawMask = robustMaskResult.mask;
        mask = robustMask;
        globalBox = robustBox;
      }
    }

    if (globalBox === null) {
      return {
        regions: [],
        layout: preferredLayout === MultiTextLayout.AUTO ? MultiTextLayout.HORIZONTAL : preferredLayout,
        borderMedian: originalBorderMedian,
        threshold: threshold,
        scale: reduced.scale,
        message: '未检测到可分割的手写文字区域',
      };
    }

    const layout: MultiTextLayout = preferredLayout === MultiTextLayout.AUTO
      ? MultiCharacterSegmenter.detectLayout(globalBox)
      : preferredLayout;

    const ranges: Range1D[] = layout === MultiTextLayout.HORIZONTAL
      ? MultiCharacterSegmenter.segmentHorizontal(mask, reduced.width, globalBox)
      : MultiCharacterSegmenter.segmentVertical(mask, reduced.width, globalBox);

    const reducedBoxes: BBox[] = [];
    for (let i = 0; i < ranges.length; i++) {
      const range: Range1D = ranges[i];
      const box: BBox | null = layout === MultiTextLayout.HORIZONTAL
        ? MultiCharacterSegmenter.tightBoxForXRange(mask, reduced.width, reduced.height, globalBox, range)
        : MultiCharacterSegmenter.tightBoxForYRange(mask, reduced.width, reduced.height, globalBox, range);
      if (box !== null && box.w > 0 && box.h > 0) {
        reducedBoxes.push(box);
      }
    }

    // 防止算法异常产生过多碎片。优先保留面积较大的字符框，再按阅读顺序排序。
    let boxes: BBox[] = reducedBoxes;
    if (boxes.length > MultiCharacterSegmenter.MAX_CHARACTERS) {
      boxes = boxes
        .slice()
        .sort((a: BBox, b: BBox) => (b.w * b.h) - (a.w * a.h))
        .slice(0, MultiCharacterSegmenter.MAX_CHARACTERS);
    }

    if (layout === MultiTextLayout.HORIZONTAL) {
      boxes.sort((a: BBox, b: BBox) => a.x - b.x);
    } else {
      boxes.sort((a: BBox, b: BBox) => a.y - b.y);
    }

    const regions: CharacterRegion[] = [];
    const sx: number = width / reduced.width;
    const sy: number = height / reduced.height;

    for (let i = 0; i < boxes.length; i++) {
      const box: BBox = boxes[i];
      const margin: number = Math.max(2, Math.round(Math.max(box.w, box.h) * 0.10));
      const expanded: BBox = MultiCharacterSegmenter.expandBox(
        box,
        margin,
        reduced.width,
        reduced.height
      );

      const fullX: number = Math.max(0, Math.floor(expanded.x * sx));
      const fullY: number = Math.max(0, Math.floor(expanded.y * sy));
      const fullRight: number = Math.min(width, Math.ceil((expanded.x + expanded.w) * sx));
      const fullBottom: number = Math.min(height, Math.ceil((expanded.y + expanded.h) * sy));
      const fgCount: number = MultiCharacterSegmenter.countForegroundInBox(
        mask,
        reduced.width,
        box
      );

      regions.push({
        x: fullX,
        y: fullY,
        width: Math.max(1, fullRight - fullX),
        height: Math.max(1, fullBottom - fullY),
        order: i,
        foregroundRatio: fgCount / Math.max(1, box.w * box.h),
      });
    }

    const layoutText: string = layout === MultiTextLayout.HORIZONTAL ? '横排' : '竖排';
    const message: string = regions.length === 0
      ? '检测到文字，但未获得稳定字符分割框'
      : '已按' + layoutText + '分割出 ' + regions.length + ' 个字符区域';

    console.info(
      '[MultiCharacterSegmenter] layout=' + layout +
      ', chars=' + regions.length +
      ', threshold=' + threshold +
      ', scale=' + reduced.scale.toFixed(3) +
      ', bbox=' + globalBox.w + 'x' + globalBox.h
    );

    return {
      regions: regions,
      layout: layout,
      borderMedian: originalBorderMedian,
      threshold: threshold,
      scale: reduced.scale,
      message: message,
    };
  }

  private static segmentHorizontal(
    mask: Uint8Array,
    width: number,
    box: BBox
  ): Range1D[] {
    const projection: number[] = MultiCharacterSegmenter.columnProjection(mask, width, box);
    const ranges: Range1D[] = [];
    MultiCharacterSegmenter.recursiveSplit(
      projection,
      box.x,
      box.w,
      box.h,
      ranges,
      0
    );
    ranges.sort((a: Range1D, b: Range1D) => a.start - b.start);
    return ranges;
  }

  private static segmentVertical(
    mask: Uint8Array,
    width: number,
    box: BBox
  ): Range1D[] {
    const projection: number[] = MultiCharacterSegmenter.rowProjection(mask, width, box);
    const ranges: Range1D[] = [];
    MultiCharacterSegmenter.recursiveSplit(
      projection,
      box.y,
      box.h,
      box.w,
      ranges,
      0
    );
    ranges.sort((a: Range1D, b: Range1D) => a.start - b.start);
    return ranges;
  }

  /**
   * 递归切分一维投影。
   * span <= 1.18 * referenceSize 时默认视为单字；只有明显过宽/过高才寻找切分点。
   */
  private static recursiveSplit(
    projection: number[],
    globalStart: number,
    span: number,
    referenceSize: number,
    output: Range1D[],
    depth: number
  ): void {
    if (span <= 0) return;
    if (output.length >= MultiCharacterSegmenter.MAX_CHARACTERS) return;
    if (depth >= 16 || span <= Math.max(4, referenceSize * 1.18)) {
      output.push({ start: globalStart, end: globalStart + span - 1 });
      return;
    }

    const localOffset: number = globalStart;
    const minPart: number = Math.max(3, Math.round(referenceSize * 0.28));
    const localStart: number = 0;
    const localEnd: number = span - 1;
    const best: GapCandidate | null = MultiCharacterSegmenter.findBestGap(
      projection,
      localStart,
      localEnd,
      minPart,
      referenceSize
    );

    if (best === null) {
      output.push({ start: globalStart, end: globalStart + span - 1 });
      return;
    }

    const cut: number = best.center;
    const leftSpan: number = cut;
    const rightSpan: number = span - cut;
    if (leftSpan < minPart || rightSpan < minPart) {
      output.push({ start: globalStart, end: globalStart + span - 1 });
      return;
    }

    const leftProjection: number[] = projection.slice(0, cut);
    const rightProjection: number[] = projection.slice(cut);
    MultiCharacterSegmenter.recursiveSplit(
      leftProjection,
      localOffset,
      leftSpan,
      referenceSize,
      output,
      depth + 1
    );
    MultiCharacterSegmenter.recursiveSplit(
      rightProjection,
      localOffset + cut,
      rightSpan,
      referenceSize,
      output,
      depth + 1
    );
  }

  /**
   * 优先选择真正的低投影空隙；若字符相互接触，再允许在中部寻找弱谷值。
   */
  private static findBestGap(
    projection: number[],
    start: number,
    end: number,
    minPart: number,
    referenceSize: number
  ): GapCandidate | null {
    const length: number = end - start + 1;
    if (length <= minPart * 2) return null;

    const lowThreshold: number = Math.max(1, Math.round(referenceSize * 0.025));
    const minGapWidth: number = Math.max(1, Math.round(referenceSize * 0.035));
    const candidates: GapCandidate[] = [];

    let i: number = start + minPart;
    const stop: number = end - minPart;
    while (i <= stop) {
      if (projection[i] <= lowThreshold) {
        const gapStart: number = i;
        let valley: number = projection[i];
        while (i <= stop && projection[i] <= lowThreshold) {
          if (projection[i] < valley) valley = projection[i];
          i++;
        }
        const gapEnd: number = i - 1;
        const gapWidth: number = gapEnd - gapStart + 1;
        if (gapWidth >= minGapWidth) {
          const center: number = Math.round((gapStart + gapEnd + 1) / 2);
          const balance: number = 1.0 - Math.abs(center - length / 2) / Math.max(1, length / 2);
          candidates.push({
            start: gapStart,
            end: gapEnd,
            center: center,
            width: gapWidth,
            valley: valley,
            score: gapWidth * 2.0 + balance * referenceSize * 0.08,
          });
        }
      } else {
        i++;
      }
    }

    if (candidates.length > 0) {
      candidates.sort((a: GapCandidate, b: GapCandidate) => b.score - a.score);
      return candidates[0];
    }

    // 接触字兜底：只在中间 30%~70% 范围找明显低谷，避免随意切开单个复杂字。
    if (length < referenceSize * 1.65) {
      return null;
    }
    const valleyStart: number = Math.max(minPart, Math.round(length * 0.30));
    const valleyEnd: number = Math.min(length - minPart - 1, Math.round(length * 0.70));
    let minValue: number = Number.MAX_SAFE_INTEGER;
    let minIndex: number = -1;
    for (let x = valleyStart; x <= valleyEnd; x++) {
      if (projection[x] < minValue) {
        minValue = projection[x];
        minIndex = x;
      }
    }
    const weakValleyLimit: number = Math.max(2, Math.round(referenceSize * 0.10));
    if (minIndex > 0 && minValue <= weakValleyLimit) {
      return {
        start: minIndex,
        end: minIndex,
        center: minIndex,
        width: 1,
        valley: minValue,
        score: 1,
      };
    }
    return null;
  }

  private static tightBoxForXRange(
    mask: Uint8Array,
    width: number,
    height: number,
    globalBox: BBox,
    range: Range1D
  ): BBox | null {
    const x0: number = Math.max(globalBox.x, range.start);
    const x1: number = Math.min(globalBox.x + globalBox.w - 1, range.end);
    return MultiCharacterSegmenter.findBoundingBoxInRect(
      mask,
      width,
      height,
      x0,
      globalBox.y,
      Math.max(1, x1 - x0 + 1),
      globalBox.h
    );
  }

  private static tightBoxForYRange(
    mask: Uint8Array,
    width: number,
    height: number,
    globalBox: BBox,
    range: Range1D
  ): BBox | null {
    const y0: number = Math.max(globalBox.y, range.start);
    const y1: number = Math.min(globalBox.y + globalBox.h - 1, range.end);
    return MultiCharacterSegmenter.findBoundingBoxInRect(
      mask,
      width,
      height,
      globalBox.x,
      y0,
      globalBox.w,
      Math.max(1, y1 - y0 + 1)
    );
  }

  private static detectLayout(box: BBox): MultiTextLayout {
    if (box.h > box.w * 1.22) {
      return MultiTextLayout.VERTICAL;
    }
    return MultiTextLayout.HORIZONTAL;
  }

  private static columnProjection(mask: Uint8Array, width: number, box: BBox): number[] {
    const result: number[] = new Array<number>(box.w);
    for (let x = 0; x < box.w; x++) {
      let count: number = 0;
      const gx: number = box.x + x;
      for (let y = 0; y < box.h; y++) {
        if (mask[(box.y + y) * width + gx] !== 0) count++;
      }
      result[x] = count;
    }
    return result;
  }

  private static rowProjection(mask: Uint8Array, width: number, box: BBox): number[] {
    const result: number[] = new Array<number>(box.h);
    for (let y = 0; y < box.h; y++) {
      let count: number = 0;
      const gy: number = box.y + y;
      for (let x = 0; x < box.w; x++) {
        if (mask[gy * width + box.x + x] !== 0) count++;
      }
      result[y] = count;
    }
    return result;
  }

  private static findBoundingBox(mask: Uint8Array, width: number, height: number): BBox | null {
    return MultiCharacterSegmenter.findBoundingBoxInRect(mask, width, height, 0, 0, width, height);
  }

  private static findBoundingBoxInRect(
    mask: Uint8Array,
    width: number,
    height: number,
    x0: number,
    y0: number,
    rectW: number,
    rectH: number
  ): BBox | null {
    let minX: number = width;
    let minY: number = height;
    let maxX: number = -1;
    let maxY: number = -1;
    const right: number = Math.min(width, x0 + rectW);
    const bottom: number = Math.min(height, y0 + rectH);

    for (let y = Math.max(0, y0); y < bottom; y++) {
      for (let x = Math.max(0, x0); x < right; x++) {
        if (mask[y * width + x] !== 0) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < 0 || maxY < 0) return null;
    return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 };
  }

  private static expandBox(box: BBox, margin: number, width: number, height: number): BBox {
    const x: number = Math.max(0, box.x - margin);
    const y: number = Math.max(0, box.y - margin);
    const right: number = Math.min(width, box.x + box.w + margin);
    const bottom: number = Math.min(height, box.y + box.h + margin);
    return { x: x, y: y, w: Math.max(1, right - x), h: Math.max(1, bottom - y) };
  }

  private static countForegroundInBox(mask: Uint8Array, width: number, box: BBox): number {
    let count: number = 0;
    for (let y = box.y; y < box.y + box.h; y++) {
      for (let x = box.x; x < box.x + box.w; x++) {
        if (mask[y * width + x] !== 0) count++;
      }
    }
    return count;
  }

  private static countMask(mask: Uint8Array): number {
    let count: number = 0;
    for (let i = 0; i < mask.length; i++) {
      if (mask[i] !== 0) count++;
    }
    return count;
  }

  /** 平均池化版本用于灰纸局部对比度分析，避免 min-pooling 把纹理噪声过度放大。 */
  private static downsampleAverage(
    src: Uint8Array,
    width: number,
    height: number,
    maxDim: number
  ): GrayImage {
    const longSide: number = Math.max(width, height);
    if (longSide <= maxDim) {
      const copied: Uint8Array = new Uint8Array(src.length);
      copied.set(src);
      return { data: copied, width: width, height: height, scale: 1.0 };
    }

    const factor: number = longSide / maxDim;
    const dstW: number = Math.max(1, Math.round(width / factor));
    const dstH: number = Math.max(1, Math.round(height / factor));
    const dst: Uint8Array = new Uint8Array(dstW * dstH);

    for (let dy = 0; dy < dstH; dy++) {
      const sy0: number = Math.floor(dy * height / dstH);
      const sy1: number = Math.max(sy0 + 1, Math.ceil((dy + 1) * height / dstH));
      for (let dx = 0; dx < dstW; dx++) {
        const sx0: number = Math.floor(dx * width / dstW);
        const sx1: number = Math.max(sx0 + 1, Math.ceil((dx + 1) * width / dstW));
        let sum: number = 0;
        let count: number = 0;
        for (let sy = sy0; sy < Math.min(height, sy1); sy++) {
          for (let sx = sx0; sx < Math.min(width, sx1); sx++) {
            sum += src[sy * width + sx];
            count++;
          }
        }
        dst[dy * dstW + dx] = count > 0 ? Math.round(sum / count) : 255;
      }
    }

    return {
      data: dst,
      width: dstW,
      height: dstH,
      scale: Math.max(width / dstW, height / dstH),
    };
  }

  /**
   * 多字分割用局部对比度掩膜：消除纸张底色/阴影，再保留成簇的深色墨迹。
   */
  private static buildLocalContrastMask(
    working: Uint8Array,
    width: number,
    height: number
  ): ContrastMaskResult {
    const radius: number = Math.max(
      5,
      Math.min(28, Math.round(Math.min(width, height) * 0.06))
    );
    const stride: number = width + 1;
    const integral: Float64Array = new Float64Array((width + 1) * (height + 1));
    for (let y = 0; y < height; y++) {
      let rowSum: number = 0;
      for (let x = 0; x < width; x++) {
        rowSum += working[y * width + x];
        integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + rowSum;
      }
    }

    const contrast: Uint8Array = new Uint8Array(width * height);
    const histogram: number[] = new Array<number>(256);
    for (let i = 0; i < 256; i++) histogram[i] = 0;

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
        const value: number = Math.round(
          Math.max(0, Math.min(255, localMean - working[y * width + x]))
        );
        contrast[y * width + x] = value;
        histogram[value]++;
      }
    }

    const total: number = contrast.length;
    const p90: number = MultiCharacterSegmenter.histogramPercentile(histogram, total, 0.90);
    const threshold: number = Math.max(10, Math.min(80, p90 + 3));
    const mask: Uint8Array = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      mask[i] = contrast[i] >= threshold + 2 ? 1 : 0;
    }

    return {
      mask: MultiCharacterSegmenter.keepClusteredComponents(mask, width, height),
      threshold: threshold,
    };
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
   * 去除远离主体的卡片边框碎片，但保留同一文字行/列内的多个字符。
   * 多字场景不能像单字一样只围绕最大组件，因此使用“面积 + 距离整体验证”的宽松策略。
   */
  private static keepClusteredComponents(
    mask: Uint8Array,
    width: number,
    height: number
  ): Uint8Array {
    const total: number = width * height;
    const visited: Uint8Array = new Uint8Array(total);
    const labels: Int32Array = new Int32Array(total);
    const queue: Int32Array = new Int32Array(total);
    const areas: number[] = [];
    const minXs: number[] = [];
    const minYs: number[] = [];
    const maxXs: number[] = [];
    const maxYs: number[] = [];
    const edgeLike: boolean[] = [];
    const minArea: number = Math.max(3, Math.round(total * 0.00008));
    const edgeMargin: number = Math.max(1, Math.round(Math.min(width, height) * 0.01));

    let id: number = 0;
    for (let start = 0; start < total; start++) {
      if (mask[start] === 0 || visited[start] !== 0) continue;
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
        labels[current] = id + 1;
        const y: number = Math.floor(current / width);
        const x: number = current - y * width;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (
          x <= edgeMargin || y <= edgeMargin ||
          x >= width - 1 - edgeMargin || y >= height - 1 - edgeMargin
        ) touchesEdge = true;

        const left: number = current - 1;
        const right: number = current + 1;
        const up: number = current - width;
        const down: number = current + width;
        if (x > 0 && mask[left] !== 0 && visited[left] === 0) {
          visited[left] = 1; queue[tail++] = left;
        }
        if (x + 1 < width && mask[right] !== 0 && visited[right] === 0) {
          visited[right] = 1; queue[tail++] = right;
        }
        if (y > 0 && mask[up] !== 0 && visited[up] === 0) {
          visited[up] = 1; queue[tail++] = up;
        }
        if (y + 1 < height && mask[down] !== 0 && visited[down] === 0) {
          visited[down] = 1; queue[tail++] = down;
        }
      }

      const cw: number = maxX - minX + 1;
      const ch: number = maxY - minY + 1;
      areas.push(tail);
      minXs.push(minX);
      minYs.push(minY);
      maxXs.push(maxX);
      maxYs.push(maxY);
      edgeLike.push(touchesEdge && (
        cw > width * 0.65 || ch > height * 0.65 || tail > total * 0.08
      ));
      id++;
    }

    let maxArea: number = 0;
    for (let i = 0; i < areas.length; i++) {
      if (!edgeLike[i] && areas[i] > maxArea) maxArea = areas[i];
    }
    if (maxArea <= 0) return new Uint8Array(total);

    const keep: boolean[] = new Array<boolean>(areas.length);
    for (let i = 0; i < areas.length; i++) {
      keep[i] = !edgeLike[i] && (
        areas[i] >= minArea || areas[i] >= maxArea * 0.02
      );
    }

    const result: Uint8Array = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      const label: number = labels[i];
      if (label > 0 && keep[label - 1]) result[i] = 1;
    }
    return result;
  }

  private static downsampleMin(src: Uint8Array, width: number, height: number, maxDim: number): GrayImage {
    const longSide: number = Math.max(width, height);
    if (longSide <= maxDim) {
      const copied: Uint8Array = new Uint8Array(src.length);
      copied.set(src);
      return { data: copied, width: width, height: height, scale: 1.0 };
    }

    const factor: number = longSide / maxDim;
    const dstW: number = Math.max(1, Math.round(width / factor));
    const dstH: number = Math.max(1, Math.round(height / factor));
    const dst: Uint8Array = new Uint8Array(dstW * dstH);

    for (let dy = 0; dy < dstH; dy++) {
      const sy0: number = Math.floor(dy * height / dstH);
      const sy1: number = Math.max(sy0 + 1, Math.ceil((dy + 1) * height / dstH));
      for (let dx = 0; dx < dstW; dx++) {
        const sx0: number = Math.floor(dx * width / dstW);
        const sx1: number = Math.max(sx0 + 1, Math.ceil((dx + 1) * width / dstW));
        let minValue: number = 255;
        for (let sy = sy0; sy < Math.min(height, sy1); sy++) {
          for (let sx = sx0; sx < Math.min(width, sx1); sx++) {
            const value: number = src[sy * width + sx];
            if (value < minValue) minValue = value;
          }
        }
        dst[dy * dstW + dx] = minValue;
      }
    }

    return { data: dst, width: dstW, height: dstH, scale: Math.max(width / dstW, height / dstH) };
  }

  private static buildMask(gray: Uint8Array, threshold: number): Uint8Array {
    const mask: Uint8Array = new Uint8Array(gray.length);
    for (let i = 0; i < gray.length; i++) {
      mask[i] = gray[i] < threshold ? 1 : 0;
    }
    return mask;
  }

  /** 去除单个孤立噪点，但保留连续细笔画和小点笔画。 */
  private static despeckleMask(mask: Uint8Array, width: number, height: number): Uint8Array {
    const dst: Uint8Array = new Uint8Array(mask.length);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx: number = y * width + x;
        if (mask[idx] === 0) continue;

        let neighbors: number = 0;
        const y0: number = Math.max(0, y - 1);
        const y1: number = Math.min(height - 1, y + 1);
        const x0: number = Math.max(0, x - 1);
        const x1: number = Math.min(width - 1, x + 1);
        for (let ny = y0; ny <= y1; ny++) {
          for (let nx = x0; nx <= x1; nx++) {
            if (mask[ny * width + nx] !== 0) neighbors++;
          }
        }
        if (neighbors >= 2) dst[idx] = 1;
      }
    }
    return dst;
  }

  private static toGrayscale(rgba: Uint8Array, width: number, height: number): Uint8Array {
    const gray: Uint8Array = new Uint8Array(width * height);
    for (let i = 0; i < width * height; i++) {
      const idx: number = i * 4;
      gray[i] = Math.round(
        rgba[idx] * 0.299 + rgba[idx + 1] * 0.587 + rgba[idx + 2] * 0.114
      );
    }
    return gray;
  }

  private static invert(src: Uint8Array): Uint8Array {
    const dst: Uint8Array = new Uint8Array(src.length);
    for (let i = 0; i < src.length; i++) dst[i] = 255 - src[i];
    return dst;
  }

  private static borderMedian(gray: Uint8Array, width: number, height: number): number {
    const histogram: number[] = new Array<number>(256);
    for (let i = 0; i < 256; i++) histogram[i] = 0;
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
    let foundLeft: boolean = false;
    for (let v = 0; v < 256; v++) {
      cumulative += histogram[v];
      if (!foundLeft && cumulative > leftRank) {
        leftValue = v;
        foundLeft = true;
      }
      if (cumulative > rightRank) {
        rightValue = v;
        break;
      }
    }
    return (leftValue + rightValue) / 2.0;
  }

  private static otsuThreshold(gray: Uint8Array): number {
    const histogram: number[] = new Array<number>(256);
    for (let i = 0; i < 256; i++) histogram[i] = 0;
    for (let i = 0; i < gray.length; i++) histogram[gray[i]]++;

    let totalSum: number = 0;
    for (let i = 0; i < 256; i++) totalSum += i * histogram[i];

    let backgroundWeight: number = 0;
    let backgroundSum: number = 0;
    let maxVariance: number = -1;
    let bestThreshold: number = 127;
    const total: number = gray.length;

    for (let t = 0; t < 256; t++) {
      backgroundWeight += histogram[t];
      if (backgroundWeight === 0) continue;
      const foregroundWeight: number = total - backgroundWeight;
      if (foregroundWeight === 0) break;

      backgroundSum += t * histogram[t];
      const meanBg: number = backgroundSum / backgroundWeight;
      const meanFg: number = (totalSum - backgroundSum) / foregroundWeight;
      const diff: number = meanBg - meanFg;
      const variance: number = backgroundWeight * foregroundWeight * diff * diff;
      if (variance > maxVariance) {
        maxVariance = variance;
        bestThreshold = t;
      }
    }
    return bestThreshold;
  }

  private static validateInput(rgba: Uint8Array, width: number, height: number): void {
    if (width <= 0 || height <= 0) throw new Error('Invalid image size: ' + width + 'x' + height);
    if (rgba.length < width * height * 4) {
      throw new Error('RGBA buffer too small for multi-character segmentation');
    }
  }
}
