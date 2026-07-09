function openMetricsModal(id) {
    const modal = document.getElementById(id);
    if (!modal) return;
    modal.classList.add("is-open");
    modal.setAttribute("aria-hidden", "false");
    document.body.classList.add("modal-open");
  }
  
  function closeMetricsModal(id) {
    const modal = document.getElementById(id);
    if (!modal) return;
    modal.classList.remove("is-open");
    modal.setAttribute("aria-hidden", "true");
    document.body.classList.remove("modal-open");
  }
  
  function toggleItinerarySelection(checkbox) {
    const card = checkbox.closest(".selectable-itinerary-card");
    if (!card) return;
  
    if (checkbox.checked) {
      card.classList.add("selected");
    } else {
      card.classList.remove("selected");
    }
  }
  
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".itinerary-checkbox").forEach((checkbox) => {
      const card = checkbox.closest(".selectable-itinerary-card");
      if (!card) return;
  
      if (checkbox.checked) {
        card.classList.add("selected");
      }
  
      card.addEventListener("click", function (e) {
        const isInteractive =
          e.target.closest("input") ||
          e.target.closest("button") ||
          e.target.closest("a") ||
          e.target.closest("summary") ||
          e.target.closest("details");
  
        if (isInteractive) return;
  
        checkbox.checked = !checkbox.checked;
        toggleItinerarySelection(checkbox);
      });
    });
  
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        document.querySelectorAll(".metrics-modal.is-open").forEach((modal) => {
          modal.classList.remove("is-open");
          modal.setAttribute("aria-hidden", "true");
        });
        document.body.classList.remove("modal-open");
      }
    });
  });