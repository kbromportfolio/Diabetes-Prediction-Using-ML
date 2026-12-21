document.querySelectorAll(".field input").forEach((input) => {
  input.addEventListener("input", () => {
    input.removeAttribute("aria-invalid");
    input.removeAttribute("aria-describedby");

    const error = document.getElementById(`${input.id}-error`);
    if (error) {
      error.textContent = "";
      error.hidden = true;
    }
  });
});