// Applies the saved or system colour theme before the page paints (loaded synchronously in <head>).
(function () {
  try {
    var t = localStorage.getItem("theme");
    if (!t) t = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    document.documentElement.dataset.theme = t;
  } catch (e) { /* storage blocked: keep the light theme */ }
})();
