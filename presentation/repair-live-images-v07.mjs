import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// Rehydrate existing image sources only. All native slide content and image
// identities/placement are preserved; this is deliberately not a deck rebuild.
export async function repairLiveImagesV07({ presentation: p }) {
  if (p.slides.items.length !== 22) throw new Error('Expected the final 22-slide deck.');
  const dir = path.dirname(fileURLToPath(import.meta.url));
  const sources = JSON.parse(await fs.readFile(path.join(dir, 'math-v07/sources.json'), 'utf8'));
  const formulaByAlt = new Map(Object.entries(sources).map(([name, v]) => [v.latex, name]));
  const owners = [
    ...p.slides.items.map((owner, i) => ({ owner, key: `slide-${i + 1}` })),
    ...p.masters.items.map(owner => ({ owner, key: `master-${owner.id}` })),
    ...p.layouts.items.filter(l => !p.masters.items.some(m => m.id === l.id))
      .map(owner => ({ owner, key: `layout-${owner.id}` })),
  ];
  const plan = [];
  const properties = ['frame', 'crop', 'fit', 'geometry', 'borderRadius',
    'rotation', 'flipHorizontal', 'flipVertical', 'lockAspectRatio'];
  // The imported master has unset defaults. Artifact Tool setters normalize
  // omitted flip flags to false, which is the same displayed state.
  const equivalent = (property, before, after) => {
    if (JSON.stringify(before) === JSON.stringify(after)) return true;
    if (before !== undefined) return false;
    const defaults = { fit: 'contain', geometry: 'rect', borderRadius: 0,
      rotation: 0, flipHorizontal: false, flipVertical: false, lockAspectRatio: false };
    return property in defaults && after === defaults[property];
  };
  for (const { owner, key } of owners) {
    for (const image of owner.images.items) {
      let filename;
      const formula = formulaByAlt.get(image.alt);
      if (formula) filename = path.join(dir, 'math-v07', `${formula}.png`);
      else if (key === 'slide-1' && image.alt === 'НИУ ВШЭ') filename = path.join(dir, 'assets/hse_logo_white.png');
      else if (key === 'slide-1' && image.alt === 'ФКН') filename = path.join(dir, 'assets/fkn_logo_white.png');
      else if (key === 'master-fe772f1a-ca00-41b7-8422-dae5ddd46c84'
        && image.id === '1' && image.frame.left === 56 && image.frame.top === 28)
        filename = path.join(dir, 'assets/hse_logo_navy.png');
      else throw new Error(`Unmapped image ${key}/${image.id}: ${image.alt}`);
      const before = Object.fromEntries(properties.map(k => [k, image[k]]));
      plan.push({ image, key, filename, bytes: await fs.readFile(filename), before,
        id: image.id, alt: image.alt, prompt: image.prompt });
    }
  }
  if (plan.length !== 20) throw new Error(`Expected 20 images, found ${plan.length}.`);
  const slideIds = p.slides.items.map(s => s.id);
  for (const item of plan) {
    item.image.replace({ blob: new Uint8Array(item.bytes), contentType: 'image/png',
      alt: item.alt, ...(item.prompt ? { prompt: item.prompt } : {}) });
    for (const property of properties) {
      item.image[property] = item.before[property];
    }
    if (item.image.id !== item.id || item.image.alt !== item.alt
      || properties.some(k => !equivalent(k, item.before[k], item.image[k])))
      throw new Error(`Image metadata changed: ${item.key}/${item.id}; ${JSON.stringify({
        beforeId: item.id, afterId: item.image.id,
        properties: properties.filter(k => JSON.stringify(item.image[k]) !== JSON.stringify(item.before[k]))
          .map(k => ({ property: k, before: item.before[k], after: item.image[k] })),
      })}`);
  }
  if (JSON.stringify(slideIds) !== JSON.stringify(p.slides.items.map(s => s.id)))
    throw new Error('Slide identity changed.');
  return { slides: 22, rehydratedImages: plan.length,
    imageSources: plan.map(({ key, id, filename }) => ({ owner: key, id, file: path.basename(filename) })) };
}
