/* Escape dismisses the header dropdown only while it is a hover menu. */
/* Below 768px the header list drops aria-hidden as soon as it appears. */
(function () {
  var desktop = window.matchMedia("(min-width: 768px)");

  function whenReady(run) {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", run);
    } else {
      run();
    }
  }

  function menus() {
    return document.querySelectorAll(".sy-head-links .link > ul");
  }

  function buttonsFor(menu) {
    return document.querySelectorAll('[aria-controls="' + menu.id + '"]');
  }

  function remember(menu, open) {
    var ids = (document.body.getAttribute("data-expanded") || "")
      .trim()
      .split(/\s+/)
      .filter(Boolean)
      .filter(function (id) {
        return id !== menu.id;
      });
    if (open) {
      ids.push(menu.id);
    }
    document.body.setAttribute("data-expanded", ids.join(" "));
    buttonsFor(menu).forEach(function (button) {
      button.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  function closeMenu(menu) {
    var trigger = menu.parentElement.querySelector("button");
    var restore = menu.contains(document.activeElement);
    menu.setAttribute("aria-hidden", "true");
    menu.setAttribute("data-dismissed", "true");
    remember(menu, false);
    if (restore && trigger) {
      trigger.focus();
    }
  }

  function shown(menu) {
    return getComputedStyle(menu).visibility !== "hidden";
  }

  function releaseNarrow() {
    menus().forEach(function (menu) {
      menu.removeAttribute("aria-hidden");
      menu.removeAttribute("data-dismissed");
    });
  }

  whenReady(function () {
    document.addEventListener("keydown", function (event) {
      if (event.key !== "Escape" || !desktop.matches) {
        return;
      }
      menus().forEach(function (menu) {
        if (shown(menu)) {
          closeMenu(menu);
        }
      });
    });

    document.querySelectorAll(".sy-head-links .link").forEach(function (item) {
      item.addEventListener("pointerleave", function () {
        if (!desktop.matches) {
          return;
        }
        var menu = item.querySelector(":scope > ul");
        if (menu && menu.getAttribute("aria-hidden") === "true") {
          menu.removeAttribute("aria-hidden");
          menu.removeAttribute("data-dismissed");
        }
      });
    });

    desktop.addEventListener("change", function () {
      if (!desktop.matches) {
        releaseNarrow();
      }
    });

    menus().forEach(function (menu) {
      new MutationObserver(function () {
        if (desktop.matches || menu.getAttribute("aria-hidden") !== "true") {
          return;
        }
        menu.removeAttribute("aria-hidden");
      }).observe(menu, {
        attributes: true,
        attributeFilter: ["aria-hidden"],
      });
    });
  });
})();
