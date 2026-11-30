document.getElementById("go").onclick = async () => {
  const title = document.getElementById("title").value;
  const msg = document.getElementById("msg");
  const list = document.getElementById("list");
  msg.textContent = "Searching... (the first search builds the model, it can take a moment)";
  list.innerHTML = "";
  const res = await fetch("/recommend?title=" + encodeURIComponent(title));
  const d = await res.json();
  if (!res.ok) { msg.textContent = d.error; return; }
  msg.textContent = "Because you liked: " + d.book;
  list.innerHTML = d.recommendations
    .map(r => `<li>${r.title} <small>(distance ${r.distance})</small></li>`).join("");
};
