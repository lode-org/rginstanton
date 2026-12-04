/* Break a nowrap code span only when it is wider than its column.
   The breaks sit after "_", "::", and a dot in an identifier.
   A decimal point stays inside its number. A token that fits,
   including "-V", is left as one span. */
(function () {
  var selector = ".yue p code span.pre, .yue li code span.pre, .yue dt code span.pre";

  function digit(ch) {
    return ch >= "0" && ch <= "9";
  }

  function pieces(text) {
    var out = [];
    var buf = "";
    for (var i = 0; i < text.length; i++) {
      var ch = text.charAt(i);
      var two = text.slice(i, i + 2);
      if (two === "::") {
        buf += "::";
        out.push(buf);
        buf = "";
        i += 1;
        continue;
      }
      buf += ch;
      if (ch === "_") {
        out.push(buf);
        buf = "";
        continue;
      }
      if (ch === "." && !(digit(text.charAt(i - 1)) && digit(text.charAt(i + 1)))) {
        out.push(buf);
        buf = "";
        continue;
      }
      if (ch === "-" && /[A-Za-z0-9]/.test(text.charAt(i - 1))) {
        out.push(buf);
        buf = "";
      }
    }
    if (buf) out.push(buf);
    return out;
  }

  function available(span) {
    var block = span.closest("p, li, dt");
    if (!block) return span.parentElement ? span.parentElement.clientWidth : 0;
    var style = getComputedStyle(block);
    return block.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  }

  function widthOf(node) {
    var range = document.createRange();
    range.selectNodeContents(node);
    return range.getBoundingClientRect().width;
  }

  function soften(span) {
    if (span.classList.contains("rgi-soft")) return;
    var room = available(span);
    if (room < 1 || widthOf(span) <= room + 1) return;
    var text = span.textContent;
    var parts = pieces(text);
    span.classList.add("rgi-soft");
    if (parts.length < 2) {
      span.classList.add("rgi-over");
      return;
    }
    span.textContent = "";
    parts.forEach(function (part, index) {
      var atom = document.createElement("span");
      atom.className = "rgi-atom";
      atom.textContent = part;
      span.appendChild(atom);
      if (index < parts.length - 1) span.appendChild(document.createElement("wbr"));
    });
    span.querySelectorAll(".rgi-atom").forEach(function (atom) {
      if (widthOf(atom) > available(span) + 1) atom.classList.add("rgi-over");
    });
  }

  function run() {
    document.querySelectorAll(selector).forEach(soften);
  }

  function boot() {
    if (document.fonts && document.fonts.status !== "loaded") {
      document.fonts.ready.then(run);
    } else {
      run();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
  window.addEventListener("resize", run);
})();
