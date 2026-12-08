import {
    FaceLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

let faceLandmarker;
let cameraStream;
let animationFrame;
let lastRequestedShape = "";

let measurementHistory = [];
let shapeHistory = [];
let lastAveraged = null;

const video = document.getElementById("camera");
const canvas = document.getElementById("faceCanvas");
const ctx = canvas ? canvas.getContext("2d") : null;

const status = document.getElementById("status");
const faceShape = document.getElementById("faceShape");
const hairstyleList = document.getElementById("hairstyleList");


// ==================================================================
// FACE SHAPE REFERENCE VALUES
//
// length   = face length / cheek width
// forehead = forehead width / cheek width
// jaw      = jaw width / cheek width
//
// These are starting values. To make them accurate, open your website
// with  ?debug=1  at the end of the address, e.g.
//   https://hairstyles-ai-1.onrender.com/?debug=1
// then use the calibration panel (bottom-left) to save samples and
// copy a ready-made replacement for this block.
// ==================================================================
const DEFAULT_SHAPES = {
    Oval:    { length: 1.32, forehead: 0.80, jaw: 0.77 },
    Round:   { length: 1.18, forehead: 0.80, jaw: 0.82 },
    Square:  { length: 1.20, forehead: 0.82, jaw: 0.88 },
    Oblong:  { length: 1.42, forehead: 0.79, jaw: 0.78 },
    Heart:   { length: 1.30, forehead: 0.86, jaw: 0.68 },
    Diamond: { length: 1.30, forehead: 0.70, jaw: 0.70 }
};

// How much each measurement normally varies between people.
// Used so that length, forehead and jaw all count fairly.
const SPREAD = { length: 0.08, forehead: 0.05, jaw: 0.05 };

const STORAGE_KEY = "hairfit_samples_v1";
const PRIOR_WEIGHT = 2;

function loadSamples() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        return raw ? JSON.parse(raw) : {};
    } catch (e) {
        return {};
    }
}

function storeSamples(samples) {
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(samples));
    } catch (e) {
        console.warn("Could not save samples:", e);
    }
}

// Mix the default values with any samples saved in THIS browser (debug mode)
function buildShapes() {

    const samples = loadSamples();
    const result = {};

    for (const [name, base] of Object.entries(DEFAULT_SHAPES)) {

        const list = Array.isArray(samples[name]) ? samples[name] : [];
        const n = list.length;

        let sumL = 0, sumF = 0, sumJ = 0;

        list.forEach(s => {
            sumL += s.length;
            sumF += s.forehead;
            sumJ += s.jaw;
        });

        result[name] = {
            length: (base.length * PRIOR_WEIGHT + sumL) / (PRIOR_WEIGHT + n),
            forehead: (base.forehead * PRIOR_WEIGHT + sumF) / (PRIOR_WEIGHT + n),
            jaw: (base.jaw * PRIOR_WEIGHT + sumJ) / (PRIOR_WEIGHT + n)
        };
    }

    return result;
}

let SHAPES = buildShapes();


async function loadFaceModel() {
    status.textContent = "Loading AI model...";

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath: "/static/models/face_landmarker.task",
                delegate: "CPU"
            },
            runningMode: "VIDEO",
            numFaces: 1
        }
    );

    status.textContent = "AI model ready!";
}


// Convert landmarks to pixels and straighten the head tilt (roll),
// so a tilted head does not change the measurements.
function makeProjector(points) {

    const w = video.videoWidth;
    const h = video.videoHeight;

    const a = points[33];
    const b = points[263];

    const theta = Math.atan2((b.y - a.y) * h, (b.x - a.x) * w);
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);

    const project = index => {
        const x = points[index].x * w;
        const y = points[index].y * h;

        return {
            x: x * cos + y * sin,
            y: -x * sin + y * cos
        };
    };

    return {
        project,
        tiltDegrees: Math.abs(theta * 180 / Math.PI)
    };
}


// Calculate facial measurements
function getFaceMeasurements(points) {

    if (!points || points.length < 455) {
        return null;
    }

    const { project } = makeProjector(points);

    const cheeks = Math.abs(project(234).x - project(454).x);
    const forehead = Math.abs(project(103).x - project(332).x);
    const jaw = Math.abs(project(172).x - project(397).x);
    const length = Math.abs(project(152).y - project(10).y);

    if (
        !Number.isFinite(length) ||
        !Number.isFinite(forehead) ||
        !Number.isFinite(cheeks) ||
        !Number.isFinite(jaw) ||
        length <= 0 ||
        forehead <= 0 ||
        cheeks <= 0 ||
        jaw <= 0
    ) {
        return null;
    }

    return {
        lengthRatio: length / cheeks,
        foreheadRatio: forehead / cheeks,
        jawRatio: jaw / cheeks
    };
}


// Check whether face is approximately facing the camera
function isFaceFacingCamera(points) {

    const { project, tiltDegrees } = makeProjector(points);

    const nose = project(1);
    const leftCheek = project(234);
    const rightCheek = project(454);

    const leftDistance = Math.abs(nose.x - leftCheek.x);
    const rightDistance = Math.abs(nose.x - rightCheek.x);

    const smallerDistance = Math.min(leftDistance, rightDistance);
    const largerDistance = Math.max(leftDistance, rightDistance);

    if (smallerDistance < 1) {
        return false;
    }

    const yawRatio = largerDistance / smallerDistance;

    return yawRatio < 1.35 && tiltDegrees < 25;
}


// Average recent measurements
function averageMeasurements(history) {

    const total = history.length;

    if (total === 0) {
        return null;
    }

    return {
        lengthRatio:
            history.reduce((sum, item) => sum + item.lengthRatio, 0) / total,

        foreheadRatio:
            history.reduce((sum, item) => sum + item.foreheadRatio, 0) / total,

        jawRatio:
            history.reduce((sum, item) => sum + item.jawRatio, 0) / total
    };
}


// Pick the face shape whose reference values are closest
function estimateFaceShape(m) {

    if (
        !m ||
        !Number.isFinite(m.lengthRatio) ||
        !Number.isFinite(m.foreheadRatio) ||
        !Number.isFinite(m.jawRatio)
    ) {
        return "Uncertain";
    }

    let bestShape = "Uncertain";
    let bestScore = Infinity;

    for (const [name, p] of Object.entries(SHAPES)) {

        const dl = (m.lengthRatio - p.length) / SPREAD.length;
        const df = (m.foreheadRatio - p.forehead) / SPREAD.forehead;
        const dj = (m.jawRatio - p.jaw) / SPREAD.jaw;

        const score = dl * dl + df * df + dj * dj;

        if (score < bestScore) {
            bestScore = score;
            bestShape = name;
        }
    }

    return bestShape;
}


// Stabilise result using recent frames
function getStableShape(shape) {

    shapeHistory.push(shape);

    if (shapeHistory.length > 15) {
        shapeHistory.shift();
    }

    const counts = {};

    shapeHistory.forEach(item => {
        counts[item] = (counts[item] || 0) + 1;
    });

    let bestShape = "Uncertain";
    let bestCount = 0;

    for (const [name, count] of Object.entries(counts)) {
        if (count > bestCount) {
            bestShape = name;
            bestCount = count;
        }
    }

    if (bestCount >= 8 && bestShape !== "Uncertain") {
        return bestShape;
    }

    return "Uncertain";
}


// Load hairstyle recommendations and pictures
async function loadRecommendations(shape) {

    if (shape === lastRequestedShape) {
        return;
    }

    lastRequestedShape = shape;

    hairstyleList.innerHTML =
        "<p>Finding hairstyles for you... 💗</p>";

    try {

        const response = await fetch(
            `/api/recommendations/${encodeURIComponent(shape)}`
        );

        if (!response.ok) {
            throw new Error("Could not load recommendations");
        }

        const data = await response.json();

        hairstyleList.replaceChildren();

        if (!Array.isArray(data.hairstyles) || data.hairstyles.length === 0) {
            hairstyleList.textContent =
                "No recommendations available.";
            return;
        }

        data.hairstyles.forEach(style => {

            const card = document.createElement("div");
            card.className = "hairstyle-card";

            const image = document.createElement("img");

            // Clean image path ("images/a.png", "/images/a.png" or "static/images/a.png")
            const imagePath = String(style.image || "")
                .replace(/^\/+/, "")
                .replace(/^static\//, "");

            image.src = `/static/${imagePath}`;
            image.alt = style.name;
            image.className = "hairstyle-image";

            image.onerror = function () {

                console.error("Image not found:", this.src);

                const missing = document.createElement("div");
                missing.className = "hairstyle-image-missing";
                missing.textContent = "Image not found: " + imagePath;
                missing.style.cssText =
                    "padding:20px;text-align:center;background:#ffe3f1;" +
                    "color:#a0245f;border-radius:12px;font-size:14px;";

                this.replaceWith(missing);
            };

            const title = document.createElement("h3");
            title.textContent = style.name;

            const category = document.createElement("p");
            category.textContent = style.category;

            card.appendChild(image);
            card.appendChild(title);
            card.appendChild(category);

            if (style.video) {

                const button = document.createElement("button");
                button.textContent = "▶ Watch Tutorial";
                button.className = "tutorial-button";

                button.onclick = function () {

                    let player = card.querySelector(".tutorial-video");

                    if (player) {
                        player.remove();
                        button.textContent = "▶ Watch Tutorial";
                        return;
                    }

                    player = document.createElement("iframe");
                    player.className = "tutorial-video";
                    player.src = style.video + "?autoplay=1";
                    player.title = style.name + " Tutorial";
                    player.width = "100%";
                    player.height = "220";

                    player.allow =
                        "autoplay; encrypted-media; picture-in-picture";

                    player.allowFullscreen = true;

                    card.appendChild(player);

                    button.textContent = "✖ Close Tutorial";
                };

                card.appendChild(button);
            }

            hairstyleList.appendChild(card);
        });

    } catch (error) {

        console.error(error);

        hairstyleList.textContent =
            "Unable to load hairstyles. Please try again.";

        lastRequestedShape = "";
    }
}


// Start camera
async function startCamera() {

    try {

        if (!video || !canvas || !ctx || !status || !faceShape || !hairstyleList) {
            throw new Error("Required HTML elements are missing.");
        }

        if (cameraStream) {
            stopCamera();
        }

        if (!faceLandmarker) {
            await loadFaceModel();
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "user"
            },
            audio: false
        });

        video.srcObject = cameraStream;

        await new Promise((resolve, reject) => {
            video.onloadedmetadata = resolve;
            video.onerror = reject;
        });

        await video.play();

        measurementHistory = [];
        shapeHistory = [];
        lastRequestedShape = "";

        status.textContent =
            "Camera started. Detecting your face...";

        detectFace();

    } catch (error) {

        console.error(error);

        status.textContent =
            "Camera or AI error: " + error.message;
    }
}


function resetAnalysis() {
    measurementHistory = [];
    shapeHistory = [];
    lastRequestedShape = "";
}


// Detect face
function detectFace() {

    if (
        !faceLandmarker ||
        !video ||
        video.readyState < 2 ||
        !video.videoWidth
    ) {
        animationFrame = requestAnimationFrame(detectFace);
        return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    try {

        const results = faceLandmarker.detectForVideo(
            video,
            performance.now()
        );

        if (results.faceLandmarks.length > 0) {

            const points = results.faceLandmarks[0];

            // Draw facial landmarks
            for (const point of points) {

                ctx.beginPath();

                ctx.arc(
                    point.x * canvas.width,
                    point.y * canvas.height,
                    1.5,
                    0,
                    2 * Math.PI
                );

                ctx.fillStyle = "#ff4fa3";
                ctx.fill();
            }

            if (!isFaceFacingCamera(points)) {

                resetAnalysis();

                faceShape.textContent =
                    "Please look straight at the camera.";

                status.textContent =
                    "Adjust your head position...";

            } else {

                status.textContent =
                    "Face detected successfully! 💗";

                const measurements = getFaceMeasurements(points);

                if (measurements) {

                    measurementHistory.push(measurements);

                    if (measurementHistory.length > 15) {
                        measurementHistory.shift();
                    }

                    if (measurementHistory.length >= 15) {

                        const averaged =
                            averageMeasurements(measurementHistory);

                        lastAveraged = averaged;

                        const estimated = estimateFaceShape(averaged);
                        const stableShape = getStableShape(estimated);

                        updateDebugReadout(averaged, estimated);

                        if (stableShape === "Uncertain") {

                            faceShape.textContent =
                                "Analysing your face... Please wait.";

                        } else {

                            faceShape.textContent =
                                "Estimated face shape: " + stableShape;

                            loadRecommendations(stableShape);
                        }
                    }

                } else {

                    resetAnalysis();

                    faceShape.textContent =
                        "Unable to measure face. Adjust your position.";
                }
            }

        } else {

            status.textContent =
                "Please position your face inside the camera.";

            faceShape.textContent =
                "Waiting for face analysis...";

            resetAnalysis();
        }

    } catch (error) {

        console.error("Face detection error:", error);

        status.textContent =
            "Face detection error. Please restart the camera.";
    }

    animationFrame = requestAnimationFrame(detectFace);
}


// Stop camera
function stopCamera() {

    if (animationFrame) {
        cancelAnimationFrame(animationFrame);
        animationFrame = null;
    }

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    if (video) {
        video.srcObject = null;
    }

    if (ctx && canvas) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    resetAnalysis();
    lastAveraged = null;

    if (status) {
        status.textContent = "Camera stopped.";
    }

    if (faceShape) {
        faceShape.textContent =
            "Waiting for face analysis...";
    }

    if (hairstyleList) {
        hairstyleList.innerHTML =
            "<p>Start your camera to discover your hairstyles.</p>";
    }
}


// ==================================================================
// CALIBRATION PANEL  (only appears when the address ends with ?debug=1)
// Visitors never see this.
// ==================================================================
const DEBUG = new URLSearchParams(window.location.search).has("debug");

let dbgReadout = null;
let dbgInfo = null;
let dbgText = null;
let dbgShape = null;

function updateDebugReadout(m, estimated) {

    if (!DEBUG || !dbgReadout) {
        return;
    }

    dbgReadout.textContent =
        "L " + m.lengthRatio.toFixed(2) +
        "  F " + m.foreheadRatio.toFixed(2) +
        "  J " + m.jawRatio.toFixed(2) +
        "  → " + estimated;
}

function refreshDebugCounts() {

    const samples = loadSamples();

    dbgInfo.textContent =
        "Saved samples: " +
        Object.keys(DEFAULT_SHAPES)
            .map(name => name + " " + (samples[name] ? samples[name].length : 0))
            .join(" · ");
}

function createDebugPanel() {

    const panel = document.createElement("div");

    panel.style.cssText =
        "position:fixed;left:10px;bottom:10px;z-index:9999;" +
        "background:rgba(255,255,255,0.96);border:2px solid #ff4fa3;" +
        "border-radius:12px;padding:10px;font:13px/1.4 sans-serif;" +
        "color:#333;max-width:290px;box-shadow:0 4px 12px rgba(0,0,0,0.25);";

    const options = Object.keys(DEFAULT_SHAPES)
        .map(name => `<option value="${name}">${name}</option>`)
        .join("");

    panel.innerHTML =
        '<div style="font-weight:700;margin-bottom:4px">Calibration (only you see this)</div>' +
        '<div id="dbgReadout" style="font-family:monospace;margin-bottom:6px">Start the camera...</div>' +
        '<select id="dbgShape" style="width:100%;margin-bottom:6px">' + options + '</select>' +
        '<div style="display:flex;gap:6px;flex-wrap:wrap">' +
        '<button id="dbgSave">Save sample</button>' +
        '<button id="dbgCode">Show code</button>' +
        '<button id="dbgClear">Clear</button>' +
        '</div>' +
        '<div id="dbgInfo" style="margin-top:6px;font-size:12px"></div>' +
        '<textarea id="dbgText" rows="9" style="display:none;width:100%;margin-top:6px;font:11px monospace"></textarea>';

    document.body.appendChild(panel);

    dbgReadout = panel.querySelector("#dbgReadout");
    dbgInfo = panel.querySelector("#dbgInfo");
    dbgText = panel.querySelector("#dbgText");
    dbgShape = panel.querySelector("#dbgShape");

    panel.querySelector("#dbgSave").onclick = function () {

        if (!lastAveraged) {
            dbgInfo.textContent = "No face measured yet. Look at the camera first.";
            return;
        }

        const samples = loadSamples();
        const name = dbgShape.value;

        if (!Array.isArray(samples[name])) {
            samples[name] = [];
        }

        samples[name].push({
            length: lastAveraged.lengthRatio,
            forehead: lastAveraged.foreheadRatio,
            jaw: lastAveraged.jawRatio
        });

        storeSamples(samples);
        SHAPES = buildShapes();
        resetAnalysis();
        refreshDebugCounts();
    };

    panel.querySelector("#dbgCode").onclick = function () {

        const lines = Object.entries(SHAPES).map(([name, p]) =>
            "    " + name + ": { length: " + p.length.toFixed(2) +
            ", forehead: " + p.forehead.toFixed(2) +
            ", jaw: " + p.jaw.toFixed(2) + " }"
        );

        dbgText.value =
            "const DEFAULT_SHAPES = {\n" + lines.join(",\n") + "\n};";

        dbgText.style.display = "block";
        dbgText.select();
    };

    panel.querySelector("#dbgClear").onclick = function () {

        try {
            localStorage.removeItem(STORAGE_KEY);
        } catch (e) {
            // ignore
        }

        SHAPES = buildShapes();
        resetAnalysis();
        dbgText.style.display = "none";
        refreshDebugCounts();
    };

    refreshDebugCounts();
}

if (DEBUG) {
    createDebugPanel();
}


window.startCamera = startCamera;
window.stopCamera = stopCamera;
