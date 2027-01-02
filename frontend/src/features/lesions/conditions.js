export const conditionNames = Object.freeze({
  ACK: 'Actinic keratosis',
  BCC: 'Basal cell carcinoma',
  MEL: 'Melanoma',
  NEV: 'Melanocytic nevus',
  SCC: 'Squamous cell carcinoma',
  SEK: 'Seborrheic keratosis',
});

export const photoDate = value => {
  const date = new Date(value);
  return value && Number.isFinite(date.getTime())
    ? date.toLocaleDateString('en-GB', {day:'numeric', month:'short', year:'numeric'})
    : 'Date unavailable';
};
