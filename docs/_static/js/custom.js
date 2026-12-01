// Prefix docs page views so GoatCounter keeps them apart from /colab/ redirect opens.
window.goatcounter = {path: function (p) { return '/docs' + p; }};

$(document).ready(function () {
    $('a.external').attr('target', '_blank');
});
