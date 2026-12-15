// The SVG owns both timelines. Keep playback local so controls never rerun the form.
export default function ({ parentElement, data }) {
    const svg = parentElement.querySelector("svg");
    const toggle = parentElement.querySelector(".toggle");
    const replay = parentElement.querySelector(".replay");
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

    function play(playing) {
        if (playing) svg.unpauseAnimations();
        else svg.pauseAnimations();
        const label = playing ? "Pause logo animation" : "Play logo animation";
        toggle.title = label;
        toggle.setAttribute("aria-label", label);
        toggle.classList.toggle("paused", !playing);
    }

    function restart() {
        svg.setCurrentTime(0);
        play(true);
    }

    function still() {
        play(false);
        svg.setCurrentTime(svg.querySelector("#reveal > set").getSimpleDuration());
    }

    // Show the completed logo behind the notice. Start once the visitor can see it.
    if (data.waiting) {
        still();
        svg.dataset.waiting = "true";
    } else if (!svg.dataset.started || svg.dataset.waiting) {
        delete svg.dataset.waiting;
        svg.dataset.started = "true";
        if (reduced.matches) still();
        else restart();
    }

    const onMotionChange = () => reduced.matches ? still() : restart();
    reduced.addEventListener("change", onMotionChange);
    toggle.onclick = () => play(svg.animationsPaused());
    replay.onclick = restart;
    return () => reduced.removeEventListener("change", onMotionChange);
}
