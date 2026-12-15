'use strict';

const PAGE_SIZE = 25;
const ROW_LIMIT = 1000;
const number = new Intl.NumberFormat('zh-TW');
const selected = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
const editor = selected.sql;
const tableList = selected['table-list'];
const resultMessage = selected['result-message'];
let session = null;
let currentFile = null;
let busy = null;
let operation = 0;
let activeTable = null;
let tableButtons = new Map();
let results = [];
let pageIndex = 0;

function runInWorker(maxRows) {
  let engine;
  let database;

  function listTables(db) {
    const sql = `SELECT name, type FROM main.sqlite_schema
      WHERE type IN ('table', 'view') AND name NOT GLOB 'sqlite_*'
      ORDER BY type, name COLLATE NOCASE`;
    return (db.exec(sql)[0]?.values || []).map(([name, type]) => ({ name, type }));
  }

  function inspectColumns(name) {
    if (name === null) return [];
    try {
      const sql = "SELECT name, type, pk FROM pragma_table_xinfo(?, 'main')";
      return database.exec(sql, [name])[0]?.values || [];
    } catch {
      return [];
    }
  }

  function query(sql, tableName) {
    const started = performance.now();
    const results = [];
    let statements = 0;
    for (const statement of database.iterateStatements(sql)) {
      statements++;
      const columns = statement.getColumnNames();
      if (!columns.length) {
        statement.step();
        continue;
      }
      const rows = [];
      while (rows.length < maxRows && statement.step()) {
        rows.push(statement.get(null, { useBigInt: true }));
      }
      const truncated = rows.length === maxRows && statement.step();
      results.push({ columns, rows, truncated });
    }
    const elapsed = performance.now() - started;
    const tables = listTables(database);
    return { results, statements, elapsed, tables, columns: inspectColumns(tableName) };
  }

  self.onmessage = async ({ data: { id, action, buffer, sql, tableName } }) => {
    try {
      let result;
      if (action === 'open') {
        const SQLite = await (engine ??= initSqlJs());
        database = new SQLite.Database(new Uint8Array(buffer));
        result = listTables(database);
      } else {
        result = query(sql, tableName);
      }
      self.postMessage({ id, result });
    } catch (error) {
      self.postMessage({ id, error: String(error.message || error) });
    }
  };
}

function createSession() {
  if (!globalThis.sqliteEngineSource) throw new Error('無法載入 SQLite 引擎。');
  const script = new Blob([globalThis.sqliteEngineSource, `\n(${runInWorker})(${ROW_LIMIT});`], { type: 'text/javascript' });
  const url = URL.createObjectURL(script);
  let worker;
  try {
    worker = new Worker(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  let id = 0;
  const pending = new Map();
  worker.onmessage = ({ data }) => {
    const request = pending.get(data.id);
    if (!request) return;
    pending.delete(data.id);
    if ('error' in data) request.reject(new Error(data.error));
    else request.resolve(data.result);
  };
  function close(error = new Error('查詢已停止。')) {
    worker.terminate();
    worker = null;
    for (const request of pending.values()) request.reject(error);
    pending.clear();
  }
  worker.onerror = event => {
    event.preventDefault();
    close(new Error(event.message || 'SQLite 引擎無法啟動。'));
  };
  return {
    close() { if (worker) close(); },
    request(action, data, transfer = []) {
      if (!worker) return Promise.reject(new Error('SQLite 引擎已停止。請重新開啟資料庫。'));
      return new Promise((resolve, reject) => {
        const requestId = ++id;
        worker.postMessage({ id: requestId, action, ...data }, transfer);
        pending.set(requestId, { resolve, reject });
      });
    },
  };
}

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

const keywords = new Set('ABORT ACTION ADD ALL ALTER ANALYZE AND AS ASC ATTACH BEGIN BETWEEN BY CASE CAST CHECK COLLATE COMMIT CREATE CROSS CURRENT_DATE CURRENT_TIME CURRENT_TIMESTAMP DATABASE DEFAULT DELETE DESC DETACH DISTINCT DROP ELSE END ESCAPE EXCEPT EXISTS EXPLAIN FALSE FILTER FOLLOWING FOREIGN FROM FULL GENERATED GLOB GROUP GROUPS HAVING IF IGNORE IN INDEX INNER INSERT INTERSECT INTO IS JOIN KEY LEFT LIKE LIMIT MATCH MATERIALIZED NATURAL NOT NOTHING NULL NULLS OFFSET ON OR ORDER OUTER OVER PARTITION PLAN PRAGMA PRECEDING PRIMARY QUERY RANGE RECURSIVE REFERENCES REGEXP RELEASE RENAME REPLACE RETURNING RIGHT ROLLBACK ROW ROWS SAVEPOINT SELECT SET TABLE TEMP THEN TO TRANSACTION TRIGGER TRUE UNION UNIQUE UPDATE USING VACUUM VALUES VIEW VIRTUAL WHEN WHERE WINDOW WITH'.split(' '));
const sqlTokens = /--[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|'(?:''|[^'])*(?:'|$)|"(?:""|[^"])*(?:"|$)|`(?:``|[^`])*(?:`|$)|\[[^\]]*\]|\b(?:0x[0-9a-f]+|\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b|[a-z_][\w$]*/gi;

function syncEditorScroll() {
  selected.highlight.scrollTop = editor.scrollTop;
  selected.highlight.scrollLeft = editor.scrollLeft;
  selected['line-numbers'].scrollTop = editor.scrollTop;
}

function refreshEditor() {
  const sql = editor.value;
  const lines = sql.split('\n').length;
  selected['line-numbers'].textContent = Array.from({ length: lines }, (_, i) => i + 1).join('\n');
  const fragment = document.createDocumentFragment();
  let offset = 0;
  for (const { index, 0: token } of sql.matchAll(sqlTokens)) {
    fragment.append(sql.slice(offset, index));
    if (token.startsWith('--') || token.startsWith('/*')) fragment.append(element('span', token, 'token-comment'));
    else if (token.startsWith("'")) fragment.append(element('span', token, 'token-string'));
    else if (/^\d/.test(token)) fragment.append(element('span', token, 'token-number'));
    else if (keywords.has(token.toUpperCase())) fragment.append(element('span', token, 'token-keyword'));
    else fragment.append(token);
    offset = index + token.length;
  }
  fragment.append(sql.slice(offset), '\n');
  selected.highlight.replaceChildren(fragment);
  syncEditorScroll();
  selected['run-query'].disabled = !session || !!busy || !sql.trim();
}

function setSql(sql) {
  editor.value = sql;
  editor.setSelectionRange(0, 0);
  refreshEditor();
}

function setBusy(state) {
  busy = state;
  selected['run-query'].disabled = !session || !!busy || !editor.value.trim();
  selected['open-file'].disabled = busy === 'load';
  selected['stop-query'].hidden = busy !== 'query';
  for (const button of tableButtons.values()) button.disabled = !!busy;
}

function resetResults() {
  selected['drop-area'].hidden = true;
  selected['result-select'].hidden = true;
  selected['table-scroll'].hidden = true;
  selected['result-footer'].hidden = true;
  selected['query-time'].hidden = true;
  resultMessage.hidden = true;
  results = [];
  pageIndex = 0;
}

function showMessage(message, kind = 'status') {
  resultMessage.textContent = message;
  resultMessage.dataset.kind = kind;
  resultMessage.hidden = false;
}

function updateFileLabel(file) {
  selected.connection.dataset.active = 'true';
  selected['connection-label'].textContent = '資料庫已載入';
  selected.filename.textContent = file.name;
  selected.filename.title = file.name;
  selected.filesize.textContent = `${number.format(file.size)} 位元組`;
}

function renderSchema(tables, columns = []) {
  selected['object-count'].hidden = false;
  selected['object-count'].textContent = tables.length;
  selected['sidebar-empty'].hidden = tables.length > 0;
  selected['sidebar-empty'].textContent = '此資料庫沒有資料表或檢視。';
  if (!tables.some(({ name }) => name === activeTable)) activeTable = null;

  const previousSchema = tableList.dataset.schema;
  tableList.dataset.schema = JSON.stringify(tables);
  if (previousSchema !== tableList.dataset.schema) {
    tableButtons = new Map();
    tableList.replaceChildren(...tables.map(({ name, type }) => {
      const item = element('li');
      const button = element('button', undefined, 'table-entry');
      button.type = 'button';
      button.title = `${type === 'view' ? '檢視' : '資料表'} · ${name}`;
      const icon = element('i', undefined, 'icon icon-grid');
      icon.setAttribute('aria-hidden', 'true');
      button.append(icon, element('span', name));
      button.addEventListener('click', () => openTable(name));
      tableButtons.set(name, button);
      item.append(button);
      return item;
    }));
  }
  for (const [name, button] of tableButtons) {
    button.setAttribute('aria-pressed', String(name === activeTable));
    button.disabled = !!busy;
  }

  selected['column-section'].hidden = !columns.length;
  selected['column-count'].textContent = columns.length;
  selected['column-list'].replaceChildren(...columns.map(([name, type, primary]) => {
    const item = element('li');
    const label = element('span', undefined, 'column-name');
    if (primary) {
      const badge = element('span', 'PK', 'primary-key');
      badge.title = '主鍵';
      label.append(badge);
    }
    label.append(element('span', name));
    label.title = name;
    const columnType = element('span', type, 'column-type');
    columnType.title = type;
    item.append(label, columnType);
    return item;
  }));
}

function openTable(name) {
  if (busy) return;
  activeTable = name;
  const identifier = `"${name.replaceAll('"', '""')}"`;
  setSql(`SELECT *\nFROM ${identifier}\nLIMIT 100;`);
  return executeSql();
}

function renderCell(value) {
  if (value === null) return element('td', 'NULL', 'value-null');
  if (value instanceof Uint8Array) {
    const cell = element('td', `BLOB · ${number.format(value.length)} B`, 'value-blob');
    const hex = Array.from(value.subarray(0, 32), byte => byte.toString(16).padStart(2, '0')).join(' ');
    cell.title = hex + (value.length > 32 ? ' …' : '');
    return cell;
  }
  const text = String(value);
  const cell = element('td', text);
  cell.title = text;
  return cell;
}

function renderResult() {
  const { columns, rows, truncated } = results[Number(selected['result-picker'].value)];
  const start = pageIndex * PAGE_SIZE;
  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const head = element('thead');
  const header = element('tr');
  const indexHeader = element('th', '#', 'row-index');
  indexHeader.scope = 'col';
  header.append(indexHeader, ...columns.map(name => {
    const cell = element('th', name);
    cell.scope = 'col';
    cell.title = name;
    return cell;
  }));
  head.append(header);
  const body = element('tbody');
  body.append(...rows.slice(start, start + PAGE_SIZE).map((row, index) => {
    const line = element('tr');
    line.append(element('td', start + index + 1, 'row-index'), ...row.map(renderCell));
    return line;
  }));
  selected['results-table'].replaceChildren(head, body);
  selected['table-scroll'].hidden = false;
  selected['table-scroll'].scrollTop = 0;
  selected['result-footer'].hidden = false;
  resultMessage.hidden = rows.length !== 0;
  if (!rows.length) showMessage('查詢沒有符合的資料。');
  selected['row-info'].textContent = `${truncated ? '顯示前 ' : ''}${number.format(rows.length)} 筆 · ${number.format(columns.length)} 欄`;
  selected.pager.hidden = pageCount === 1;
  selected['page-info'].textContent = `${pageIndex + 1} / ${pageCount}`;
  selected['previous-page'].disabled = pageIndex === 0;
  selected['next-page'].disabled = pageIndex + 1 === pageCount;
}

async function executeSql() {
  const sql = editor.value.trim();
  if (!session || busy || !sql) return;
  const ticket = ++operation;
  setBusy('query');
  resetResults();
  showMessage('正在執行查詢…');
  try {
    const result = await session.request('query', { sql, tableName: activeTable });
    if (ticket !== operation) return;
    renderSchema(result.tables, result.columns);
    selected['query-time'].textContent = `${number.format(Math.round(result.elapsed))} ms`;
    selected['query-time'].hidden = false;
    results = result.results;
    if (!results.length) {
      showMessage(result.statements ? 'SQL 已執行完成。' : '請輸入要執行的 SQL 語句。');
      return;
    }
    selected['result-picker'].replaceChildren(...results.map((_, index) => {
      const option = element('option', `結果 ${index + 1}`);
      option.value = index;
      return option;
    }));
    selected['result-select'].hidden = results.length < 2;
    renderResult();
  } catch (error) {
    if (ticket === operation) showMessage(`查詢失敗\n${error.message}`, 'error');
  } finally {
    if (ticket === operation) setBusy(null);
  }
}

async function loadFile(file, { stopped = false } = {}) {
  if (!file || busy === 'load') return;
  const ticket = ++operation;
  setBusy('load');
  resetResults();
  showMessage(`正在載入 ${file.name}…`);
  let nextSession;
  let tables;
  try {
    const buffer = await file.arrayBuffer();
    const signature = new TextDecoder().decode(buffer.slice(0, 16));
    if (signature !== 'SQLite format 3\0') throw new Error('請選擇有效的 SQLite 3 資料庫檔案。');
    nextSession = createSession();
    tables = await nextSession.request('open', { buffer }, [buffer]);
  } catch (error) {
    nextSession?.close();
    if (ticket === operation) {
      if (!session) selected['drop-area'].hidden = false;
      showMessage(`無法開啟資料庫\n${error.message}`, 'error');
      setBusy(null);
    }
    return;
  }

  session?.close();
  session = nextSession;
  currentFile = file;
  const firstTable = tables[0]?.name ?? null;
  activeTable = null;
  updateFileLabel(file);
  renderSchema(tables);
  setBusy(null);
  selected.announcement.textContent = `${file.name} 已載入，找到 ${tables.length} 個資料表與檢視。`;
  if (stopped) showMessage('查詢已停止，資料庫已從原始檔案重新載入。');
  else if (firstTable !== null) openTable(firstTable);
  else {
    setSql("SELECT name, type FROM sqlite_schema ORDER BY name;");
    showMessage('此資料庫沒有資料表或檢視。');
  }
}

function selectFile() {
  if (busy !== 'load') selected['file-input'].click();
}

selected['open-file'].addEventListener('click', selectFile);
selected['drop-button'].addEventListener('click', selectFile);
selected['file-input'].addEventListener('change', event => {
  const file = event.currentTarget.files[0];
  event.currentTarget.value = '';
  loadFile(file);
});
window.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  document.body.classList.add('dragging');
});
window.addEventListener('dragleave', event => {
  if (!event.relatedTarget) document.body.classList.remove('dragging');
});
window.addEventListener('drop', event => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  document.body.classList.remove('dragging');
  loadFile(event.dataTransfer.files[0]);
});
editor.addEventListener('input', refreshEditor);
editor.addEventListener('scroll', syncEditorScroll);
editor.addEventListener('keydown', event => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    executeSql();
  }
});
selected['run-query'].addEventListener('click', executeSql);
selected['stop-query'].addEventListener('click', () => {
  if (busy !== 'query' || !currentFile) return;
  session.close();
  session = null;
  loadFile(currentFile, { stopped: true });
});
selected['result-picker'].addEventListener('change', () => {
  pageIndex = 0;
  renderResult();
});
selected['previous-page'].addEventListener('click', () => {
  pageIndex--;
  renderResult();
});
selected['next-page'].addEventListener('click', () => {
  pageIndex++;
  renderResult();
});

setSql("SELECT name, type\nFROM sqlite_schema\nWHERE type IN ('table', 'view');");
