// 論文風のドキュメントの組版。#src に並んだ段落・見出し・図表を、A4 のページ(二段組み)へ順に詰める。
// - 左の段を下まで埋めてから右の段、右が埋まったら次のページへ進む(最後のページも同じ)。
// - 二段ぶち抜きの図表(class="wide")は、ページの上に置く。いまのページに本文があれば、次のページの上へ送る。
// - 段に入りきらない図表は次の段の頭へ送り、空いた所は後ろの本文で埋める。段落は段の境で分割する。
// - 各ページの下にページ番号を入れる。
(function () {
  "use strict";
  const NO_LINE_START = "、。，．,.)）」』】〕］]%％々ー〜・：；:;!?！？";

  function el(cls) {
    const d = document.createElement("div");
    d.className = cls;
    return d;
  }

  function layout() {
    const src = document.getElementById("src");
    const pages = document.getElementById("pages");
    const front = document.querySelector(".front");
    const blocks = Array.from(src.children);
    const wideQueue = [];   // 次のページの上に置く図表
    const colQueue = [];    // 次の段の頭に置く図表
    let top, cols, ci;

    const fits = () => cols[ci].scrollHeight <= cols[ci].clientHeight + 1;
    const isFloat = (b) => b.tagName === "FIGURE" || b.tagName === "TABLE";
    const isHeading = (b) => b.tagName === "H2" || b.tagName === "H3";

    function addWide(b) {
      // ページの上に置く。本文の段が低くなりすぎるなら置かずに false を返す(上に何も無いときは必ず置く)
      top.append(b);
      if (cols[0].clientHeight < 150 && top.children.length > 1) {
        b.remove();
        return false;
      }
      return true;
    }

    function newPage() {
      const page = el("page");
      top = el("top");
      const row = el("cols");
      cols = [el("col"), el("col")];
      row.append(cols[0], cols[1]);
      const foot = el("foot");
      foot.textContent = String(pages.children.length + 1);
      page.append(top, row, foot);
      pages.append(page);
      if (pages.children.length === 1 && front) top.append(front);
      while (wideQueue.length && addWide(wideQueue[0])) wideQueue.shift();
      ci = 0;
      flushCol();
    }

    function flushCol() {
      while (colQueue.length) {
        const f = colQueue[0];
        cols[ci].append(f);
        if (!fits() && cols[ci].children.length > 1) {
          f.remove();
          return;
        }
        colQueue.shift();
      }
    }

    function nextCol() {
      if (ci === 0) {
        ci = 1;
        flushCol();
      } else {
        newPage();
      }
    }

    function cut(node, from, to) {
      // node の写しを作り、文字の位置 [from, to) だけを残す
      const copy = node.cloneNode(true);
      const walker = document.createTreeWalker(copy, NodeFilter.SHOW_TEXT);
      const texts = [];
      while (walker.nextNode()) texts.push(walker.currentNode);
      let pos = 0;
      for (const t of texts) {
        const s = pos, e = pos + t.data.length;
        pos = e;
        t.data = t.data.slice(Math.max(from, s) - s, Math.max(Math.min(to, e) - s, Math.max(from, s) - s));
      }
      copy.querySelectorAll("*").forEach((x) => {
        if (!x.textContent && x.tagName !== "BR" && x.tagName !== "IMG") x.remove();
      });
      return copy;
    }

    function splitText(b) {
      // 段落を、いまの段に入る分と残りに分ける
      const c = cols[ci];
      const text = b.textContent;
      let lo = 0, hi = text.length;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        const head = cut(b, 0, mid);
        c.append(head);
        const ok = fits();
        head.remove();
        if (ok) lo = mid; else hi = mid - 1;
      }
      const ascii = (ch) => /[A-Za-z0-9\-−.,/:%()\[\]]/.test(ch);
      while (lo > 0 && lo < text.length && (NO_LINE_START.includes(text[lo]) || (ascii(text[lo - 1]) && ascii(text[lo])))) lo--;
      if (lo < 45 || text.length - lo < 12) {   // 1 行ほどしか入らない・残らないなら分けない
        if (c.children.length === 0) {
          c.append(b);
          return;
        }
        const heads = [];   // 直前が見出しなら、見出しも一緒に次の段へ送る
        while (c.children.length > 1 && isHeading(c.lastElementChild)) {
          heads.unshift(c.lastElementChild);
          c.lastElementChild.remove();
        }
        nextCol();
        heads.forEach((x) => cols[ci].append(x));
        place(b);
        return;
      }
      const head = cut(b, 0, lo);
      head.classList.add("cont-head");
      c.append(head);
      const tail = cut(b, lo, text.length);
      tail.classList.add("cont-tail");
      nextCol();
      place(tail);
    }

    function splitList(b) {
      // 箇条書き・参考文献を、項目の単位で段に分ける
      let shell = b.cloneNode(false);
      cols[ci].append(shell);
      for (const li of Array.from(b.children)) {
        shell.append(li);
        if (!fits() && (shell.children.length > 1 || cols[ci].children.length > 1)) {
          li.remove();
          if (!shell.children.length) shell.remove();
          nextCol();
          shell = b.cloneNode(false);
          cols[ci].append(shell);
          shell.append(li);
        }
      }
    }

    function place(b) {
      const c = cols[ci];
      if (isFloat(b) && (colQueue.length || wideQueue.length)) {   // 先に送った図表を追い越さない
        colQueue.push(b);
        return;
      }
      c.append(b);
      if (fits()) {
        if (isHeading(b)) {   // 見出しだけが段の底に残らないようにする
          const room = el("probe");
          c.append(room);
          const ok = fits();
          room.remove();
          if (!ok && c.children.length > 1) {
            b.remove();
            const prev = c.lastElementChild;   // 節の見出しの直後の小節の見出しなら、節の見出しも一緒に送る
            const both = prev && isHeading(prev) && c.children.length > 1;
            if (both) prev.remove();
            nextCol();
            if (both) cols[ci].append(prev);
            cols[ci].append(b);
          }
        }
        return;
      }
      if (c.children.length === 1 && !(b.tagName === "P" || b.tagName === "DIV" || b.tagName === "OL" || b.tagName === "UL")) return;   // 段より大きい図表はそのまま置く
      b.remove();
      if (isFloat(b)) {
        colQueue.push(b);
      } else if (b.tagName === "OL" || b.tagName === "UL") {
        splitList(b);
      } else if ((b.tagName === "P" || b.tagName === "DIV") && !b.classList.contains("eq")) {
        splitText(b);
      } else {
        nextCol();
        cols[ci].append(b);
      }
    }

    newPage();
    for (const b of blocks) {
      if (b.classList.contains("wide")) {
        const empty = ci === 0 && cols[0].children.length === 0 && !wideQueue.length;
        if (!(empty && addWide(b))) wideQueue.push(b);
      } else {
        place(b);
      }
    }
    let guard = 0;
    while ((wideQueue.length || colQueue.length) && guard++ < 200) {
      if (colQueue.length) nextCol(); else newPage();
    }
    src.remove();
    document.body.classList.add("laid-out");
  }

  if (document.readyState === "complete") layout(); else window.addEventListener("load", layout);
})();
