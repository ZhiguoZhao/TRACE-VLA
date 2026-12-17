const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function pressed(buttons, active) {
  for (const button of buttons) button.setAttribute("aria-pressed", String(button === active));
}

function tabs(buttons, activate) {
  function select(index) {
    for (const [i, button] of buttons.entries()) {
      button.setAttribute("aria-selected", String(i === index));
      button.tabIndex = i === index ? 0 : -1;
    }
    activate(index);
  }

  for (const [index, button] of buttons.entries()) {
    button.addEventListener("click", () => select(index));
    button.addEventListener("keydown", (event) => {
      const destinations = {
        ArrowLeft: (index - 1 + buttons.length) % buttons.length,
        ArrowRight: (index + 1) % buttons.length,
        Home: 0,
        End: buttons.length - 1,
      };
      const destination = destinations[event.key];
      if (destination === undefined) return;
      event.preventDefault();
      select(destination);
      buttons[destination].focus();
    });
  }
}

const lightbox = $("#lightbox");
const lightboxImage = $("#lightbox-image");
const lightboxScroll = $("#lightbox-scroll");
const zoomToggle = $("#lightbox-zoom");
let zoomSource;

function openFigure(src, caption, trigger, alt = caption) {
  zoomSource = trigger;
  $("#lightbox-title").textContent = caption;
  lightboxImage.src = src;
  lightboxImage.alt = alt;
  lightboxScroll.classList.remove("zoomed");
  zoomToggle.textContent = "Zoom in";
  zoomToggle.setAttribute("aria-pressed", "false");
  lightbox.showModal();
  lightboxScroll.scrollTo(0, 0);
  $("#close-lightbox").focus();
}

$("#close-lightbox").addEventListener("click", () => lightbox.close());
lightbox.addEventListener("click", (event) => {
  if (event.target === lightbox) lightbox.close();
});
lightbox.addEventListener("close", () => zoomSource?.focus());
zoomToggle.addEventListener("click", () => {
  const active = lightboxScroll.classList.toggle("zoomed");
  zoomToggle.setAttribute("aria-pressed", String(active));
  zoomToggle.textContent = active ? "Fit to window" : "Zoom in";
  if (!active) lightboxScroll.scrollTo(0, 0);
});
for (const button of $$("[data-zoom]")) {
  button.addEventListener("click", () => openFigure(button.dataset.zoom, button.dataset.caption, button, button.dataset.alt ?? button.querySelector("img")?.alt));
}

const cases = [
  {
    title: "Turning with path-adjacent pedestrians",
    explanation: "Uncertain pedestrian motion near the turn triggers expansion. TRACE-VLA selects a shorter, cautious branch.",
    candidates: 6, ade: "1.61 → 0.53", risk: "0.33", caution: "0.42",
    entity: "Path-adjacent pedestrians", conflict: "Uncertain entry into turning corridor",
    consequence: "Reduced clearance", strategy: "Cautious", severity: "Medium",
  },
  {
    title: "Near-stop vehicle-occupied corridor",
    explanation: "Uncertain stopping clearance triggers expansion with a normal symbolic strategy. An earlier, left-shifted stop clears the predicted collision.",
    candidates: 6, ade: "1.19 → 0.20", risk: "0.14", caution: "0.30",
    entity: "Front truck", conflict: "Uncertain stopping clearance",
    consequence: "Predicted collision", strategy: "Normal", severity: "Medium",
  },
  {
    title: "Pedestrian-rich scene with off-path actors",
    explanation: "The surrounding pedestrians are weakly coupled to the ego path. Low uncertainty and zero CoR risk accompany retention of the nominal plan.",
    candidates: 1, ade: "0.38 → 0.37", risk: "0.00", caution: "0.12",
    entity: "Surrounding pedestrians", conflict: "Outside planned corridor",
    consequence: "No intervention", strategy: "Normal", severity: "Low",
  },
];
const caseTabs = $$(".case-tabs [role=tab]");
const caseViews = $$("[data-case-view]");
const caseImage = $("#case-image");
const caseZoom = $("#case-zoom");
let caseIndex = 0;
let caseView = "cameras";

function renderCaseView() {
  const cameras = caseView === "cameras";
  caseImage.src = `assets/images/case-${caseIndex + 1}-${caseView}.webp`;
  caseImage.width = cameras ? 898 : 917;
  caseImage.height = cameras ? 337 : 385;
  caseImage.alt = `${cameras ? "Six camera views" : "Bird’s-eye view and candidate trajectories"} · ${cases[caseIndex].title}`;
  caseZoom.setAttribute("aria-label", cameras ? "Enlarge six camera views" : "Enlarge bird’s-eye view and trajectories");
  $("#case-key").textContent = cameras
    ? "Warm overlays indicate risk-aware relevance. Select BEV & trajectories to compare the planned paths."
    : "Red dashed · OpenDriveVLA. Black · recorded trajectory. Gray · candidates. Yellow · TRACE-VLA selection.";
}

tabs(caseTabs, (index) => {
  caseIndex = index;
  const scene = cases[index];
  const retained = scene.candidates === 1;
  $("#case-panel").setAttribute("aria-labelledby", caseTabs[index].id);
  $("#case-policy").classList.toggle("retained", retained);
  $("#case-policy").textContent = retained ? "Nominal · 1 candidate" : "Expanded · 6 candidates";
  $("#case-title").textContent = scene.title;
  $("#case-explanation").textContent = scene.explanation;
  $("#case-ade").textContent = scene.ade;
  $("#case-risk").textContent = scene.risk;
  $("#case-caution").textContent = scene.caution;
  const fields = [scene.entity, "Within the 3 s horizon", scene.conflict, scene.consequence, scene.strategy, scene.severity, scene.risk];
  $$("#case-cor dd").forEach((field, i) => { field.textContent = fields[i]; });
  renderCaseView();
});
for (const button of caseViews) {
  button.addEventListener("click", () => {
    caseView = button.dataset.caseView;
    pressed(caseViews, button);
    renderCaseView();
  });
}
caseZoom.addEventListener("click", () => openFigure(caseImage.src, caseImage.alt, caseZoom));
$("#full-case").addEventListener("click", (event) => {
  openFigure(`assets/images/case-${caseIndex + 1}.webp`, `Figure 3 · ${cases[caseIndex].title}`, event.currentTarget);
});

const motivationText = [
  "A clearly visible pedestrian is directly in the ego corridor. The conflict is high-risk and the evidence supports braking.",
  "An occluded target can make it hard to identify the relevant evidence and assess the safety outcome. The illustrated policy slows and expands the search.",
  "A clear corridor has low risk and low uncertainty. The planner can proceed on the nominal path.",
];
const motivation = $$("[data-motivation]");
for (const button of motivation) {
  button.addEventListener("click", () => {
    pressed(motivation, button);
    $("#motivation-copy").textContent = motivationText[Number(button.dataset.motivation)];
  });
}

const overlays = {
  difference: ["figure-4", "Figure 4 · Case 01. Blue indicates stronger attention, vermilion indicates stronger uncertainty, and transparent regions indicate weak or similar responses."],
  attention: ["attention", "Decoder self-attention overlay · Case 01. Attention is averaged over heads and trajectory-token queries."],
  uncertainty: ["uncertainty", "Uncertainty projection · Case 01. The projection emphasizes selected-route regions and risk-weighted interactions."],
  compare: [null, "Drag the slider to compare the aligned decoder attention and uncertainty overlays from the source montage."],
};
const overlayButtons = $$("[data-overlay]");
const overlayImage = $("#overlay-image");
const overlayStage = $("#overlay-stage");
const splitOverlay = $("#split-overlay");
const splitControls = $("#split-controls");
const overlayZoom = $("#overlay-zoom");
let overlayMode = "difference";

for (const button of overlayButtons) {
  button.addEventListener("click", () => {
    overlayMode = button.dataset.overlay;
    const [file, description] = overlays[overlayMode];
    const split = overlayMode === "compare";
    pressed(overlayButtons, button);
    $("#overlay-caption").textContent = description;
    overlayImage.hidden = split;
    splitOverlay.hidden = splitControls.hidden = !split;
    overlayZoom.hidden = split;
    if (split) {
      for (const image of splitOverlay.querySelectorAll("img[data-src]")) {
        image.src = image.dataset.src;
        image.removeAttribute("data-src");
      }
    } else {
      overlayImage.src = `assets/images/${file}.webp`;
      overlayImage.width = overlayMode === "difference" ? 1500 : 1920;
      overlayImage.height = overlayMode === "difference" ? 625 : 720;
      overlayImage.alt = description;
    }
  });
}

const splitSlider = $("#overlay-split");
function renderSplit() {
  splitOverlay.style.setProperty("--split", `${splitSlider.value}%`);
  $("#split-output").value = `${splitSlider.value}%`;
  splitSlider.setAttribute("aria-valuetext", `${splitSlider.value} percent attention`);
}
splitSlider.addEventListener("input", renderSplit);
let dragPointer;
function dragSplit(event) {
  const { left, width } = overlayStage.getBoundingClientRect();
  splitSlider.value = String(Math.round((event.clientX - left) / width * 100));
  renderSplit();
}
splitOverlay.addEventListener("pointerdown", (event) => {
  if (event.button !== 0) return;
  dragPointer = event.pointerId;
  splitOverlay.setPointerCapture(dragPointer);
  dragSplit(event);
});
splitOverlay.addEventListener("pointermove", (event) => {
  if (event.pointerId === dragPointer) dragSplit(event);
});
splitOverlay.addEventListener("lostpointercapture", () => { dragPointer = undefined; });
overlayZoom.addEventListener("click", () => {
  openFigure(overlayImage.src, overlays[overlayMode][1], overlayZoom);
});

const resultTabs = $$(".result-tabs [role=tab]");
tabs(resultTabs, (index) => {
  for (const [i, button] of resultTabs.entries()) {
    document.getElementById(button.getAttribute("aria-controls")).hidden = i !== index;
  }
});

const copyButton = $("#copy-bibtex");
const bibtex = $("#bibtex");
let copyReset;
copyButton.addEventListener("click", async () => {
  const status = $("#copy-status");
  try {
    await navigator.clipboard.writeText(bibtex.textContent.trim() + "\n");
    copyButton.textContent = "Copied";
    status.textContent = "BibTeX copied to clipboard.";
    clearTimeout(copyReset);
    copyReset = setTimeout(() => { copyButton.textContent = "Copy BibTeX"; }, 2000);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bibtex);
    window.getSelection()?.removeAllRanges();
    window.getSelection()?.addRange(range);
    copyButton.textContent = "BibTeX selected";
    status.textContent = "BibTeX selected. Use your system copy shortcut.";
  }
});
