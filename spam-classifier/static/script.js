const messageEl = document.getElementById("message");
const classifyBtn = document.getElementById("classifyBtn");
const sampleBtn = document.getElementById("sampleBtn");
const errorBox = document.getElementById("errorBox");
const resultPanel = document.getElementById("resultPanel");
const stampMark = document.getElementById("stampMark");
const stampText = document.getElementById("stampText");
const hamBar = document.getElementById("hamBar");
const spamBar = document.getElementById("spamBar");
const hamValue = document.getElementById("hamValue");
const spamValue = document.getElementById("spamValue");
const modelName = document.getElementById("modelName");

const SAMPLES = [
  "WINNER!! You have been selected to receive a $1000 Walmart gift card. Click here to claim now: bit.ly/claim-prize",
  "Hey, are we still on for lunch tomorrow at 1pm? Let me know if that still works for you.",
  "URGENT: Your account has been suspended. Verify your identity immediately by entering your password at this link.",
  "Reminder: your dentist appointment is scheduled for Thursday at 10:30am.",
  "Congratulations! You've won a free cruise to the Bahamas. Call 1-800-555-0199 now to claim your prize before it expires!"
];

sampleBtn.addEventListener("click", () => {
  const pick = SAMPLES[Math.floor(Math.random() * SAMPLES.length)];
  messageEl.value = pick;
  messageEl.focus();
});

classifyBtn.addEventListener("click", async () => {
  const text = messageEl.value.trim();
  errorBox.hidden = true;

  if (!text) {
    errorBox.textContent = "Please enter some email/message text first.";
    errorBox.hidden = false;
    return;
  }

  classifyBtn.disabled = true;
  classifyBtn.textContent = "Inspecting...";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Something went wrong.");
    }

    renderResult(data);
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.hidden = false;
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.textContent = "Inspect message";
  }
});

function renderResult(data) {
  const isSpam = data.is_spam;
  const ham = data.confidence.ham ?? 0;
  const spam = data.confidence.spam ?? 0;

  resultPanel.hidden = false;
  // restart stamp animation
  stampMark.classList.remove("is-spam");
  void stampMark.offsetWidth;

  stampText.textContent = isSpam ? "SPAM" : "HAM";
  if (isSpam) stampMark.classList.add("is-spam");

  hamBar.style.width = ham + "%";
  spamBar.style.width = spam + "%";
  hamValue.textContent = ham + "%";
  spamValue.textContent = spam + "%";
  modelName.textContent = data.model_used;

  resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
