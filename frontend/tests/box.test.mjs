import assert from 'node:assert/strict';
import test from 'node:test';
import { boxBetween, displayBox, fitImage, imagePoint, moveBox, oppositeCorner, validBox } from '../assets/box.mjs';

test('portrait letterboxing maps display coordinates to original pixels', () => {
  const fit = fitImage(600, 300, 100, 200);
  assert.deepEqual(fit, { scale: 1.5, left: 225, top: 0, width: 150, height: 300 });
  assert.deepEqual(imagePoint(240, 30, fit, 100, 200), { x: 10, y: 20 });
  assert.deepEqual(imagePoint(420, -4, fit, 100, 200), { x: 100, y: 0 });
});

test('landscape letterboxing and display mapping round trip', () => {
  const fit = fitImage(240, 240, 960, 480);
  const box = { x: 48, y: 40, w: 80, h: 120 };
  const rect = displayBox(box, fit);
  const a = imagePoint(rect.left, rect.top, fit, 960, 480);
  const b = imagePoint(rect.left + rect.width, rect.top + rect.height, fit, 960, 480);
  assert.deepEqual(boxBetween(b, a), box);
});

test('moving and resizing remain bounded in original-image coordinates', () => {
  const box = { x: 12, y: 15, w: 40, h: 45 };
  assert.deepEqual(oppositeCorner(box, 'nw'), { x: 52, y: 60 });
  assert.deepEqual(oppositeCorner(box, 'se'), { x: 12, y: 15 });
  const moved = moveBox(box, { x: 20, y: 20 }, { x: 199, y: 190 }, 100, 80);
  assert.deepEqual(moved, { x: 60, y: 35, w: 40, h: 45 });
  assert.equal(validBox(moved, 100, 80), true);
  assert.equal(validBox({ ...moved, x: 61 }, 100, 80), false);
  assert.equal(validBox({ ...box, w: 23 }, 100, 80), false);
});
