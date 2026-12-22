// Unpublished posts toggle on the home page: unpublished posts are built (`unpublished: true` in
// _config.yml) but hidden until the toggle is switched on. The choice persists in localStorage.
(function () {
  var button = document.querySelector('.unpublished-toggle');
  var feed = document.querySelector('.feed');
  if (!button || !feed) return;

  var count = button.getAttribute('data-count');

  function apply(show) {
    feed.classList.toggle('show-unpublished', show);
    button.setAttribute('aria-pressed', show ? 'true' : 'false');
    button.textContent = (show ? 'Hide' : 'Show') + ' unpublished (' + count + ')';
    try { localStorage.setItem('show-unpublished', show ? '1' : '0'); } catch (e) {}
  }

  var saved = false;
  try { saved = localStorage.getItem('show-unpublished') === '1'; } catch (e) {}
  apply(saved);
  button.hidden = false;
  button.addEventListener('click', function () {
    apply(!feed.classList.contains('show-unpublished'));
  });
})();
