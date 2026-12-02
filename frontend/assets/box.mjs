const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

export function fitImage(viewWidth, viewHeight, imageWidth, imageHeight) {
  const scale = Math.min(viewWidth / imageWidth, viewHeight / imageHeight);
  return { scale, left: (viewWidth - imageWidth * scale) / 2, top: (viewHeight - imageHeight * scale) / 2,
    width: imageWidth * scale, height: imageHeight * scale };
}

export function imagePoint(x, y, fit, width, height) {
  return { x: clamp((x - fit.left) / fit.scale, 0, width), y: clamp((y - fit.top) / fit.scale, 0, height) };
}

export function displayBox(box, fit) {
  return { left: fit.left + box.x * fit.scale, top: fit.top + box.y * fit.scale,
    width: box.w * fit.scale, height: box.h * fit.scale };
}

export function boxBetween(a, b) {
  const [left, top, right, bottom] = [Math.min(a.x, b.x), Math.min(a.y, b.y), Math.max(a.x, b.x), Math.max(a.y, b.y)].map(Math.round);
  return { x: left, y: top, w: right - left, h: bottom - top };
}

export function moveBox(box, from, to, width, height) {
  return { ...box, x: Math.round(clamp(box.x + to.x - from.x, 0, width - box.w)),
    y: Math.round(clamp(box.y + to.y - from.y, 0, height - box.h)) };
}

export function oppositeCorner(box, corner) {
  return { x: corner.includes('w') ? box.x + box.w : box.x, y: corner.includes('n') ? box.y + box.h : box.y };
}

export function validBox(box, width, height, minSide = 24) {
  return box && [box.x, box.y, box.w, box.h].every(Number.isFinite) && box.x >= 0 && box.y >= 0 &&
    box.w >= minSide && box.h >= minSide && box.x + box.w <= width && box.y + box.h <= height;
}
