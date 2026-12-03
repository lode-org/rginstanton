document.addEventListener("click", (event) => {
  const link = event.target instanceof Element && event.target.closest("a[href]");
  if (link && ["https:", "http:"].includes(link.protocol) && link.hostname !== location.hostname) {
    window.antics?.event?.("Outbound Link", { url: link.href });
  }
});
