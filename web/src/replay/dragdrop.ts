// Drag-and-drop .olyr import. Bad files report an error and leave the app running.
import type { Replay } from '../core/types';
import { decodeOlyr } from './decode';

export interface DragDropHandlers {
  onReplays(replays: Replay[]): void;
  onError(message: string): void;
  onHover?(active: boolean): void;
}

export async function decodeFiles(files: Iterable<File>): Promise<{ replays: Replay[]; errors: string[] }> {
  const replays: Replay[] = [];
  const errors: string[] = [];
  for (const f of files) {
    try {
      replays.push(await decodeOlyr(await f.arrayBuffer(), f.name));
    } catch (err) {
      errors.push((err as Error).message || `${f.name}: unreadable`);
    }
  }
  return { replays, errors };
}

/** Installs drop handlers on `target`; returns an uninstall function. */
export function installDragDrop(target: HTMLElement, h: DragDropHandlers): () => void {
  let depth = 0;
  const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes('Files');
  const enter = (e: DragEvent) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (depth++ === 0) h.onHover?.(true);
  };
  const over = (e: DragEvent) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
  };
  const leave = () => {
    if (depth > 0 && --depth === 0) h.onHover?.(false);
  };
  const drop = async (e: DragEvent) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    h.onHover?.(false);
    const { replays, errors } = await decodeFiles(Array.from(e.dataTransfer?.files ?? []));
    errors.forEach((m) => h.onError(m));
    if (replays.length) h.onReplays(replays);
  };
  target.addEventListener('dragenter', enter);
  target.addEventListener('dragover', over);
  target.addEventListener('dragleave', leave);
  target.addEventListener('drop', drop);
  return () => {
    target.removeEventListener('dragenter', enter);
    target.removeEventListener('dragover', over);
    target.removeEventListener('dragleave', leave);
    target.removeEventListener('drop', drop);
  };
}
