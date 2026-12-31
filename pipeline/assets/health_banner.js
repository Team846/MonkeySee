(function () {
  const POLL_MS = 1000;
  const BACK_S = 10;
  const pageTitle = document.title;
  let cams = [];
  let failedPolls = 0;
  let wasOffline = false;
  let spoken = "";

  const style = document.createElement("style");
  style.textContent = `
    #cam-alerts { position: sticky; top: 0; z-index: 1000; font: 14px/1.5 Inter, Helvetica, Arial, sans-serif; }
    #cam-alerts:not(:empty) { padding: 10px 0; background: #161616; }
    .cam-alert { margin: 0 25px 8px; padding: 12px 16px; border-radius: 8px; background: #501313; color: #F7C1C1; }
    .cam-alert:last-child { margin-bottom: 0; }
    body:has(.grid) .cam-alert { margin-left: 0; margin-right: 0; }
    body:has(.grid) #cam-alerts:not(:empty) { margin: -18px 0 14px; }
    .cam-alert.slim { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 7px 16px; }
    .cam-alert.back { background: #173404; color: #C0DD97; }
    .cam-alert strong { display: block; font-size: 16px; }
    .cam-alert.slim strong { font-size: 14px; }
    .cam-alert a { color: inherit; border: 1px solid currentColor; border-radius: 14px; padding: 3px 12px; text-decoration: none; white-space: nowrap; }
    .cam-down-dot::after { content: ""; display: inline-block; width: 9px; height: 9px; margin-left: 7px; border-radius: 50%; background: #E24B4A; box-shadow: 0 0 0 2px #161616; }
    .card.cam-down { border-color: #E24B4A; box-shadow: 0 0 0 1px #E24B4A; }
    .cam-down .stream, img.cam-down { border-color: #E24B4A !important; }
    #cam-alerts-spoken { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }`;
  document.head.appendChild(style);

  const box = document.createElement("div");
  box.id = "cam-alerts";
  const live = document.createElement("div");
  live.id = "cam-alerts-spoken";
  live.setAttribute("aria-live", "assertive");

  function duration(s) {
    return s < 60 ? Math.round(s) + " s" : Math.floor(s / 60) + " min";
  }

  function headline(cam) {
    if (!cam.on_usb) return cam.name + " is not connected";
    if (!cam.ever_worked) return cam.name + " has not sent any video";
    return cam.name + " stopped sending video " + duration(cam.down_s) + " ago";
  }

  function row(title, detail, classes, port) {
    const el = document.createElement("div");
    el.className = "cam-alert " + classes;
    const text = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = title;
    text.appendChild(strong);
    if (detail) text.appendChild(document.createTextNode(detail));
    el.appendChild(text);
    if (port) {
      const link = document.createElement("a");
      link.href = "http://" + location.hostname + ":" + port + "/";
      link.textContent = "Open camera";
      el.appendChild(link);
    }
    return el;
  }

  function render() {
    const offline = failedPolls >= 2;
    const own = cams.find((c) => String(c.port) === location.port);
    const down = cams.filter((c) => c.down);
    const back = cams.filter((c) => !c.down && c.recovered_s !== null && c.recovered_s < BACK_S);
    const isFull = (c) => !own || c === own;
    const ownFirst = (a, b) => isFull(b) - isFull(a);
    const rows = [];

    if (offline) {
      rows.push(row("Lost connection to the Pi", "This page is out of date. Trying to reconnect.", ""));
    } else {
      down.sort(ownFirst).forEach((c) =>
        rows.push(isFull(c) ? row(headline(c), c.detail, "") : row(headline(c), "", "slim", c.port)));
      back.sort(ownFirst).forEach((c) =>
        rows.push(isFull(c)
          ? row(c.name + " is back", "It was out for " + duration(c.last_outage_s) + ". Dropouts since startup: " + c.dropouts + ".", "back")
          : row(c.name + " is back", "", "back slim")));
      cams.forEach((c) => {
        document.querySelectorAll('[data-port="' + c.port + '"]').forEach((el) => el.classList.toggle("cam-down-dot", c.down));
        document.querySelectorAll('.card[data-cam="' + c.id + '"]').forEach((el) => el.classList.toggle("cam-down", c.down));
        document.querySelectorAll('[data-dropouts="' + c.id + '"]').forEach((el) => {
          el.textContent = "Dropouts since startup: " + c.dropouts;
        });
      });
      if (own) document.querySelectorAll('img[src*="_feed/"]').forEach((el) => el.classList.toggle("cam-down", own.down));
    }

    box.replaceChildren(...rows);
    const title = offline ? "Pi offline" : down.length > 1 ? down.length + " cameras down" : down.length ? down[0].name + " down" : "";
    document.title = title ? "(!) " + title : pageTitle;
    const say = title || (back.length ? back.map((c) => c.name + " is back").join(", ") : "");
    if (say !== spoken) live.textContent = spoken = say;

    if (wasOffline && !offline) {
      document.querySelectorAll('img[src*="_feed/"]').forEach((img) => { img.src = img.src; });
    }
    wasOffline = offline;
  }

  async function poll() {
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), 3000);
    try {
      const res = await fetch("/api/link_status", { signal: abort.signal, cache: "no-store" });
      if (!res.ok) throw new Error(res.status);
      cams = (await res.json()).cameras;
      failedPolls = 0;
    } catch (e) {
      failedPolls += 1;
    } finally {
      clearTimeout(timer);
    }
    render();
    setTimeout(poll, POLL_MS);
  }

  document.body.prepend(box, live);
  poll();
})();
