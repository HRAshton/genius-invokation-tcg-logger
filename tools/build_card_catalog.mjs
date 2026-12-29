import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const snapshot = path.join(root, 'catalog/local-snapshot');
const local = path.join(root, 'npm/node_modules/@gi-tcg/static-data/dist/index.js');
if (!fs.existsSync(local)) throw Error('Install GIL npm dependencies first');
const base = local;
const {actionCards, characters} = await import(pathToFileURL(base));
const packageRoot = path.dirname(path.dirname(base));
const packageMeta = JSON.parse(fs.readFileSync(path.join(packageRoot, 'package.json'), 'utf8'));
const cards = actionCards.map(c => ({
  id: c.id, name: c.englishName || c.name, type: c.type,
  description: c.description || '', cost: c.playCost || [],
  art: c.cardFace || null
})).filter(c => c.art && c.name);
fs.writeFileSync(path.join(snapshot, 'action_cards.json'), JSON.stringify(cards, null, 2));
fs.writeFileSync(path.join(snapshot, 'characters.json'), JSON.stringify(
  characters.filter(c => c.englishName && c.tags).map(c => ({
    id:c.id, name:c.englishName, tags:c.tags, hp:c.hp, energy:c.maxEnergy, art:c.cardFace, icon:c.icon,
    skills:(c.skills || []).filter(s => !s.hidden).map(s => ({
      name:s.englishName || s.name, type:s.type, cost:s.playCost, description:s.description
    }))
  })), null, 2));
const provenancePath = path.join(snapshot, 'provenance.json');
const provenance = JSON.parse(fs.readFileSync(provenancePath, 'utf8'));
provenance.catalog.package_version = packageMeta.version;
provenance.catalog.package_version_verified = true;
provenance.catalog.generated_at_utc = new Date().toISOString();
fs.writeFileSync(provenancePath, JSON.stringify(provenance, null, 2) + '\n');
console.log(`Wrote ${cards.length} action cards`);
