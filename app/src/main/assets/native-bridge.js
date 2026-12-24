(function () {
  'use strict';
  const port = window.ExamAndroid;
  if (!port || typeof port.postMessage !== 'function') return;
  window.ExamNative = true;
  const pending = new Map();
  let counter = 0;
  port.onmessage = function (event) {
    try {
      const msg = JSON.parse(event.data);
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      clearTimeout(entry.timer);
      if (msg.ok) entry.resolve(msg.value);
      else entry.reject(new Error(msg.error || '処理できませんでした'));
    } catch (error) { console.error(error); }
  };
  function call(op, args = {}) {
    return new Promise((resolve, reject) => {
      const id = String(++counter);
      const timer = setTimeout(() => { pending.delete(id); reject(new Error('処理がタイムアウトしました')); }, 300000);
      pending.set(id, {resolve, reject, timer});
      try { port.postMessage(JSON.stringify({id, op, ...args})); }
      catch (error) { clearTimeout(timer); pending.delete(id); reject(error); }
    });
  }
  const toBase64 = blob => new Promise((resolve, reject) => {
    if (blob.size > 32 * 1024 * 1024) return reject(new Error('ファイルは32MB以内にしてください'));
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error);
    reader.onload = () => resolve(String(reader.result).split(',')[1]);
    reader.readAsDataURL(blob);
  });
  function fromBase64(data, type) {
    const binary = atob(data);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new Blob([bytes], {type});
  }
  class Item {
    constructor(items) { this.items = items; this.types = Object.keys(items); }
    async getType(type) { if (!(type in this.items)) throw new Error('該当する形式がありません'); return await this.items[type]; }
  }
  const clipboard = {
    writeText(text) { return call('copyText', {text: String(text)}); },
    async write(items) {
      if (!items.length) throw new Error('画像がありません');
      for (const item of items) {
        if (item.types.includes('image/png')) {
          const blob = await item.getType('image/png');
          return call('copyPng', {data: await toBase64(blob)});
        }
      }
      throw new Error('PNG画像のみ対応しています');
    },
    async read() {
      const result = await call('readClipboard');
      if (!result) return [];
      return [new Item({[result.type]: result.type === 'text/plain' ? new Blob([result.text], {type: result.type}) : fromBase64(result.data, result.type)})];
    },
    async readText() {
      const result = await call('readClipboard');
      if (result && result.type === 'text/plain') return result.text;
      return '';
    }
  };
  try {
    Object.defineProperty(navigator, 'clipboard', {value: clipboard, configurable: true});
    Object.defineProperty(window, 'ClipboardItem', {value: Item, configurable: true});
  } catch (error) { console.warn('Native clipboard bridge unavailable', error); }
  // Fetch immediately, including detached programmatic anchors used by A4 export.
  function isDownload(link) {
    return link && link.hasAttribute('download') && /^(blob:|data:)/i.test(link.href);
  }
  function saveDownload(link) {
    const filename = link.download || 'exam-export';
    fetch(link.href).then(r => r.blob()).then(async blob => {
      await call('saveFile', {filename, type: blob.type, data: await toBase64(blob)});
    }).catch(error => alert('保存できませんでした：' + error.message));
  }
  document.addEventListener('click', event => {
    const link = event.target instanceof Element && event.target.closest('a[download]');
    if (!isDownload(link)) return;
    event.preventDefault();
    saveDownload(link);
  }, true);
  const originalClick = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (isDownload(this)) return saveDownload(this);
    return originalClick.call(this);
  };
})();
