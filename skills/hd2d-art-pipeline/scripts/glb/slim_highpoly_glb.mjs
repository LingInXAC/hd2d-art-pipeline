#!/usr/bin/env node
/**
 * Offline UV-preserving & submesh-preserving high-poly GLB slimmer (zero cloud cost).
 *
 * Designed for AI-generated (e.g. Tripo 1M-2M tris) or sculpted high-poly GLB buildings/props:
 * 1. Skips meshes below --min-tris (default 150,000) or without large primary primitives (>= --protect-prim-min).
 * 2. Automatically backs up every raw source GLB to --archive-dir with SHA-256 manifest before modifying.
 * 3. Protects submeshes (primIndex >= 1, e.g. signboards/lanterns/trim) and small detail primitives
 *    (< --protect-prim-min, default 40,000 tris) 100% untouched, simplifying only heavy body primitives
 *    with meshoptimizer lockBorder=true + weld + prune.
 * 4. Preserves material/texture names & primitive order, and aborts if AABB drift exceeds --max-aabb-drift (0.015m).
 *
 * Setup (one-time inside scripts/glb/):
 *   npm install
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

function printHelp() {
  console.log(`Usage:
  node slim_highpoly_glb.mjs --input <file_or_dir> --archive-dir <backup_dir> [options]

Options:
  --input <path>             Single .glb file or directory to scan recursively (required)
  --archive-dir <dir>        Backup directory for original high-poly GLBs + manifest (required unless --dry-run)
  --out-dir <dir>            Optional separate output directory (defaults to modifying --input in place after backup)
  --target-tris <N>          Target triangle budget for primary body mesh (default: 75000)
  --min-tris <N>             Skip GLBs with total triangles below this threshold (default: 150000)
  --protect-prim-min <N>     Protect prim[0] below this tri count and all prim[>=1] (default: 40000)
  --max-error <float>        Meshoptimizer max simplification error (default: 0.015)
  --max-aabb-drift <meters>  Abort if AABB shifts more than this distance (default: 0.015)
  --dry-run                  Inspect targets and print plan without writing files
  --help, -h                 Show this help message
`);
}

function parseCliArgs(argv) {
  const cfg = {
    input: null,
    archiveDir: null,
    outDir: null,
    targetTris: 75000,
    minTris: 150000,
    protectPrimMin: 40000,
    maxError: 0.015,
    maxAabbDrift: 0.015,
    dryRun: false,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') cfg.help = true;
    else if (a === '--dry-run') cfg.dryRun = true;
    else if (a === '--input') cfg.input = argv[++i];
    else if (a === '--archive-dir') cfg.archiveDir = argv[++i];
    else if (a === '--out-dir') cfg.outDir = argv[++i];
    else if (a === '--target-tris') cfg.targetTris = Number(argv[++i]);
    else if (a === '--min-tris') cfg.minTris = Number(argv[++i]);
    else if (a === '--protect-prim-min') cfg.protectPrimMin = Number(argv[++i]);
    else if (a === '--max-error') cfg.maxError = Number(argv[++i]);
    else if (a === '--max-aabb-drift') cfg.maxAabbDrift = Number(argv[++i]);
    else throw new Error(`Unknown argument: ${a}`);
  }
  return cfg;
}

function collectGlbs(inputPath) {
  const abs = path.resolve(inputPath);
  const st = fs.statSync(abs);
  if (st.isFile()) {
    if (!abs.toLowerCase().endsWith('.glb')) throw new Error(`Not a .glb file: ${abs}`);
    return { baseDir: path.dirname(abs), files: [abs] };
  }
  const files = [];
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.isFile() && ent.name.toLowerCase().endsWith('.glb')) files.push(full);
    }
  };
  walk(abs);
  files.sort();
  return { baseDir: abs, files };
}

function sha256File(filePath) {
  const hash = crypto.createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  return hash.digest('hex');
}

function primTris(prim) {
  const idx = prim.getIndices();
  if (idx) return Math.floor(idx.getCount() / 3);
  const pos = prim.getAttribute('POSITION');
  return pos ? Math.floor(pos.getCount() / 3) : 0;
}

function countDocTris(doc) {
  let total = 0;
  for (const mesh of doc.getRoot().listMeshes()) {
    for (const p of mesh.listPrimitives()) total += primTris(p);
  }
  return total;
}

function docBounds(doc) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const mesh of doc.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute('POSITION');
      if (!pos) continue;
      const pMin = [0, 0, 0];
      const pMax = [0, 0, 0];
      pos.getMin(pMin);
      pos.getMax(pMax);
      for (let i = 0; i < 3; i++) {
        min[i] = Math.min(min[i], pMin[i]);
        max[i] = Math.max(max[i], pMax[i]);
      }
    }
  }
  return { min, max };
}

function maxBoundsDiff(a, b) {
  let d = 0;
  for (let i = 0; i < 3; i++) {
    d = Math.max(d, Math.abs(a.min[i] - b.min[i]), Math.abs(a.max[i] - b.max[i]));
  }
  return d;
}

async function main() {
  const cfg = parseCliArgs(process.argv.slice(2));
  if (cfg.help || !cfg.input) {
    printHelp();
    process.exit(cfg.help ? 0 : 2);
  }
  if (!cfg.dryRun && !cfg.archiveDir && !cfg.outDir) {
    console.error('ERROR: provide --archive-dir (or --out-dir) to protect original high-poly GLBs.');
    process.exit(2);
  }

  let NodeIO, PropertyType, ALL_EXTENSIONS, weld, simplify, prune, MeshoptSimplifier;
  try {
    ({ NodeIO, PropertyType } = await import('@gltf-transform/core'));
    ({ ALL_EXTENSIONS } = await import('@gltf-transform/extensions'));
    ({ weld, simplify, prune } = await import('@gltf-transform/functions'));
    ({ MeshoptSimplifier } = await import('meshoptimizer'));
  } catch (err) {
    console.error(
      'ERROR: Missing Node dependencies. Run `npm install` inside scripts/glb/ first.\n' + String(err.message || err)
    );
    process.exit(3);
  }

  await MeshoptSimplifier.ready;
  const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
  const { baseDir, files } = collectGlbs(cfg.input);

  const manifest = [];
  let slimmed = 0;
  let skipped = 0;

  for (const absPath of files) {
    const rel = path.relative(baseDir, absPath).replace(/\\/g, '/');
    const doc = await io.read(absPath);
    let totalTris = 0;
    let maxBodyTris = 0;
    for (const mesh of doc.getRoot().listMeshes()) {
      const prims = mesh.listPrimitives();
      for (let i = 0; i < prims.length; i++) {
        const t = primTris(prims[i]);
        totalTris += t;
        if (i === 0 && t >= cfg.protectPrimMin) {
          maxBodyTris = Math.max(maxBodyTris, t);
        }
      }
    }

    if (totalTris < cfg.minTris || maxBodyTris < cfg.protectPrimMin) {
      skipped++;
      manifest.push({ file: rel, action: 'skipped', orig_tris: totalTris });
      console.log(`[SKIP] ${rel} (tris=${totalTris.toLocaleString()}, max_body=${maxBodyTris.toLocaleString()})`);
      continue;
    }

    if (cfg.dryRun) {
      console.log(`[DRY-RUN] WOULD SLIM ${rel} (${totalTris.toLocaleString()} -> ~${cfg.targetTris.toLocaleString()} tris)`);
      continue;
    }

    const origBytes = fs.statSync(absPath).size;
    const origSha256 = sha256File(absPath);
    if (cfg.archiveDir) {
      const archPath = path.join(path.resolve(cfg.archiveDir), rel);
      if (!fs.existsSync(archPath)) {
        fs.mkdirSync(path.dirname(archPath), { recursive: true });
        fs.copyFileSync(absPath, archPath);
      }
    }

    const boundsBefore = docBounds(doc);

    // Detach and protect primIndex >= 1 (signboards/trim/lanterns) and small primitives
    const savedMeshes = [];
    for (const mesh of doc.getRoot().listMeshes()) {
      const prims = mesh.listPrimitives();
      const slots = [];
      for (let i = 0; i < prims.length; i++) {
        const p = prims[i];
        const t = primTris(p);
        if (i >= 1 || t < cfg.protectPrimMin) {
          mesh.removePrimitive(p);
          slots.push({ protectedPrim: p });
        } else {
          slots.push({ protectedPrim: null });
        }
      }
      savedMeshes.push({ mesh, slots });
    }

    const minRatio = maxBodyTris > 2500000 ? 0.004 : (cfg.targetTris <= 35000 ? 0.025 : 0.04);
    const ratio = Math.min(0.35, Math.max(minRatio, cfg.targetTris / maxBodyTris));

    await doc.transform(
      weld({ tolerance: 0.0001 }),
      simplify({
        simplifier: MeshoptSimplifier,
        ratio,
        error: cfg.maxError,
        lockBorder: true,
      }),
      prune({ propertyTypes: [PropertyType.ACCESSOR] })
    );

    // Re-insert protected primitives in original slot order
    for (const item of savedMeshes) {
      const simplified = item.mesh.listPrimitives();
      for (const sp of simplified) item.mesh.removePrimitive(sp);
      let sIdx = 0;
      for (const slot of item.slots) {
        if (slot.protectedPrim) item.mesh.addPrimitive(slot.protectedPrim);
        else if (sIdx < simplified.length) item.mesh.addPrimitive(simplified[sIdx++]);
      }
      while (sIdx < simplified.length) item.mesh.addPrimitive(simplified[sIdx++]);
    }

    const boundsAfter = docBounds(doc);
    const drift = maxBoundsDiff(boundsBefore, boundsAfter);
    if (!Number.isFinite(drift) || drift > cfg.maxAabbDrift) {
      throw new Error(`AABB drift exceeded ${cfg.maxAabbDrift}m (${drift.toFixed(4)}m) on ${rel}; aborted.`);
    }

    const outPath = cfg.outDir ? path.join(path.resolve(cfg.outDir), rel) : absPath;
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    await io.write(outPath, doc);

    const newTris = countDocTris(doc);
    const newBytes = fs.statSync(outPath).size;
    slimmed++;
    manifest.push({
      file: rel,
      action: 'slimmed',
      orig_tris: totalTris,
      new_tris: newTris,
      orig_bytes: origBytes,
      new_bytes: newBytes,
      aabb_drift_m: Number(drift.toFixed(5)),
      raw_sha256: origSha256,
    });
    console.log(
      `[SLIM] ${rel}: ${totalTris.toLocaleString()} -> ${newTris.toLocaleString()} tris, ` +
        `${(origBytes / 1048576).toFixed(2)}MB -> ${(newBytes / 1048576).toFixed(2)}MB, drift=${drift.toFixed(4)}m`
    );
  }

  if (!cfg.dryRun && cfg.archiveDir) {
    const manifestPath = path.join(path.resolve(cfg.archiveDir), 'slim_manifest.json');
    fs.mkdirSync(path.dirname(manifestPath), { recursive: true });
    fs.writeFileSync(manifestPath, JSON.stringify({ generated_at: new Date().toISOString(), files: manifest }, null, 2));
  }

  console.log(`GLB_SLIM_DONE slimmed=${slimmed} skipped=${skipped} total=${files.length}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
