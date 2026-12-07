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

const video = document.getElementById("camera");
const canvas = document.getElementById("faceCanvas");
const ctx = canvas ? canvas.getContext("2d") : null;

const status = document.getElementById("status");
const faceShape = document.getElementById("faceShape");
const hairstyleList = document.getElementById("hairstyleList");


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


// Calculate facial measurements
function getFaceMeasurements(points) {

    if (!points || points.length < 455) {
        return null;
    }

    const width = (a, b) =>
        Math.abs(points[a].x - points[b].x) * video.videoWidth;

    // Face length using both X and Y coordinates
    const dx =
        (points[10].x - points[152].x) * video.videoWidth;

    const dy =
        (points[10].y - points[152].y) * video.videoHeight;

    const length = Math.sqrt(dx * dx + dy * dy);

    const forehead = width(103, 332);
    const cheeks = width(234, 454);
    const jaw = width(172, 397);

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

    const nose = points[1];
    const leftCheek = points[234];
    const rightCheek = points[454];

    const leftDistance = Math.abs(nose.x - leftCheek.x);
    const rightDistance = Math.abs(nose.x - rightCheek.x);

    const smallerDistance = Math.min(leftDistance, rightDistance);
    const largerDistance = Math.max(leftDistance, rightDistance);

    if (smallerDistance < 0.001) {
        return false;
    }

    const yawRatio = largerDistance / smallerDistance;

    const leftEye = points[33];
    const rightEye = points[263];

    const eyeAngle = Math.abs(
        Math.atan2(
            rightEye.y - leftEye.y,
            rightEye.x - leftEye.x
        ) * 180 / Math.PI
    );

    return yawRatio < 1.35 && eyeAngle < 12;
}


// Average recent measurements
function averageMeasurements(history) {

    const total = history.length;

    if (total === 0) {
        return null;
    }

    return {
        lengthRatio:
            history.reduce(
                (sum, item) => sum + item.lengthRatio, 0
            ) / total,

        foreheadRatio:
            history.reduce(
                (sum, item) => sum + item.foreheadRatio, 0
            ) / total,

        jawRatio:
            history.reduce(
                (sum, item) => sum + item.jawRatio, 0
            ) / total
    };
}


// ------------------------------------------------------------------
// FACE SHAPE CLASSIFIER (nearest-match, so it never gets stuck on one shape)
// These are STARTING values. Open the browser console (F12), test faces
// whose shape you know, read the logged "Face measurements", and adjust
// the numbers below until the results are right.
// ------------------------------------------------------------------
const SHAPES = {
    Oval:    { length: 1.42, forehead: 0.74, jaw: 0.76 },
    Round:   { length: 1.25, forehead: 0.76, jaw: 0.82 },
    Square:  { length: 1.30, forehead: 0.77, jaw: 0.86 },
    Oblong:  { length: 1.60, forehead: 0.74, jaw: 0.78 },
    Heart:   { length: 1.40, forehead: 0.80, jaw: 0.66 },
    Diamond: { length: 1.40, forehead: 0.68, jaw: 0.68 }
};

function estimateFaceShape(m) {

console.log("Face measurements:", JSON.stringify(m));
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

        const score =
            Math.abs(m.lengthRatio - p.length) * 1.5 +
            Math.abs(m.foreheadRatio - p.forehead) * 2 +
            Math.abs(m.jawRatio - p.jaw) * 2;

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

            // Build a clean image path whatever format the backend sends
            // ("images/a.jpg", "/images/a.jpg" or "static/images/a.jpg")
            let imagePath = String(style.image || "")
                .replace(/^\/+/, "")
                .replace(/^static\//, "");

            image.src = `/static/${imagePath}`;
            image.alt = style.name;
            image.className = "hairstyle-image";

            // Show a visible message (instead of hiding) when an image is missing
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

            // Check head position
            if (!isFaceFacingCamera(points)) {

                measurementHistory = [];
                shapeHistory = [];
                lastRequestedShape = "";

                faceShape.textContent =
                    "Please look straight at the camera.";

                status.textContent =
                    "Adjust your head position...";

            } else {

                status.textContent =
                    "Face detected successfully! 💗";

                const measurements =
                    getFaceMeasurements(points);

                if (measurements) {

                    measurementHistory.push(measurements);

                    if (measurementHistory.length > 10) {
                        measurementHistory.shift();
                    }

                    if (measurementHistory.length === 10) {

                        const averaged =
                            averageMeasurements(measurementHistory);

                        const estimated =
                            estimateFaceShape(averaged);

                        const stableShape =
                            getStableShape(estimated);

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

                    measurementHistory = [];
                    shapeHistory = [];
                    lastRequestedShape = "";

                    faceShape.textContent =
                        "Unable to measure face. Adjust your position.";
                }
            }

        } else {

            status.textContent =
                "Please position your face inside the camera.";

            faceShape.textContent =
                "Waiting for face analysis...";

            measurementHistory = [];
            shapeHistory = [];
            lastRequestedShape = "";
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

    measurementHistory = [];
    shapeHistory = [];
    lastRequestedShape = "";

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


window.startCamera = startCamera;
window.stopCamera = stopCamera;
