(() => {
  const spots = [...document.querySelectorAll(".spot")];
  const closeSpots = (except) => spots.forEach((s) => s !== except && s.setAttribute("aria-expanded", "false"));
  for (const s of spots) {
    s.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = s.getAttribute("aria-expanded") !== "true";
      closeSpots(s);
      s.setAttribute("aria-expanded", String(open));
    });
  }
  document.addEventListener("click", () => closeSpots());
  document.addEventListener("keydown", (e) => e.key === "Escape" && closeSpots());

  const COLORS = { good: "#3ddc97", check: "#ffb547", bad: "#ff6b5e" };
  const LABELS = { good: "Good", check: "Check", bad: "Slouch" };
  const POSES = {
    upright:   { level: "good",  tip: "Nice and upright", sub: "Lined up with your ghost.", when: "No chime", head: "none", neck: "none", body: "none", shoulders: "none" },
    neck:      { level: "bad",   tip: "Chin back, lift your head", sub: "Ears over shoulders, then hold for 3 s.", when: "Chime after 30 s like this", head: "translateY(40px) scale(1.04)", neck: "scaleY(0.3)", body: "none", shoulders: "none" },
    phone:     { level: "bad",   tip: "Lift your phone to eye level", sub: "Hold it up, or put it down for a minute.", when: "Chime after 15 s: your eyes are off the screen", head: "translateY(52px) scale(0.98)", neck: "scaleY(0.12)", body: "none", shoulders: "none" },
    lean:      { level: "check", tip: "Sit back, too close to the screen", sub: "Slide back until your back meets the chair.", when: "Chime if it gets worse and stays", head: "none", neck: "none", body: "scale(1.22)", shoulders: "none" },
    shoulders: { level: "check", tip: "Level shoulders, left is low", sub: "Drop both shoulders and let them relax.", when: "Chime if it gets worse and stays", head: "translateX(-6px)", neck: "none", body: "none", shoulders: "rotate(-7deg)" },
    tilt:      { level: "check", tip: "Straighten head, tilting right", sub: "Look straight ahead at the screen.", when: "Chime if it gets worse and stays", head: "rotate(14deg)", neck: "none", body: "none", shoulders: "none" },
  };
  const live = document.getElementById("live");
  const verdict = document.getElementById("verdict");
  if (!live || !verdict) return;
  const parts = ["head", "neck", "body", "shoulders"].map((id) => [id, document.getElementById(id)]);
  const show = (key) => {
    const p = POSES[key];
    if (!p) return;
    live.style.setProperty("--c", COLORS[p.level]);
    for (const [id, el] of parts) el.style.transform = p[id];
    verdict.className = "verdict " + p.level;
    verdict.querySelector(".v-chip").textContent = LABELS[p.level];
    verdict.querySelector(".v-tip").textContent = p.tip;
    verdict.querySelector(".v-sub").textContent = p.sub;
    verdict.querySelector(".v-when").textContent = p.when;
  };
  for (const chip of document.querySelectorAll("[data-pose]")) {
    chip.addEventListener("click", () => {
      document.querySelectorAll("[data-pose]").forEach((c) => c.setAttribute("aria-pressed", String(c === chip)));
      show(chip.dataset.pose);
    });
  }
})();
