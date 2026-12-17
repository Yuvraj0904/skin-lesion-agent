import bcrypt from 'bcryptjs';
import mongoose from 'mongoose';

/**
 * Bcrypt cost factor (12 rounds = 4,096 key-stretching iterations).
 *
 * Chosen to align with OWASP password-storage guidance (minimum 10, 12 recommended
 * for modern hardware): provides strong resistance against offline brute-force attacks
 * while keeping interactive registration/login latency acceptable in Node.js without
 * blocking the event loop under auth rate limits.
 */
export const BCRYPT_SALT_ROUNDS = 12;

export const USER_CONSTRAINTS = Object.freeze({
  NAME_MIN_LENGTH: 2,
  NAME_MAX_LENGTH: 100,
  EMAIL_MAX_LENGTH: 254,
  PASSWORD_MIN_LENGTH: 8,
  // Bcrypt silently truncates inputs beyond 72 UTF-8 bytes; enforce a hard ceiling.
  PASSWORD_MAX_LENGTH: 72,
  PASSWORD_MAX_BYTES: 72,
});

const CONTROL_CHARS_REGEX = /[\x00-\x1f\x7f]/;
const EMAIL_LOCAL_PART_REGEX = /^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+$/;
const DOMAIN_LABEL_REGEX = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$/;
const TLD_REGEX = /^(?:[a-zA-Z]{2,}|xn--[a-zA-Z0-9-]+)$/;

/**
 * Normalize an email string consistently with the User schema.
 *
 * @param {unknown} value
 * @returns {string}
 */
export function normalizeEmail(value) {
  return typeof value === 'string' ? value.trim().toLowerCase() : '';
}

/**
 * Check whether a string contains ASCII control characters.
 *
 * @param {unknown} value
 * @returns {boolean}
 */
export function hasControlChars(value) {
  return typeof value === 'string' && CONTROL_CHARS_REGEX.test(value);
}

/**
 * Validate normalized email addresses without risking catastrophic backtracking.
 *
 * @param {unknown} value
 * @returns {boolean}
 */
export function isValidEmail(value) {
  if (typeof value !== 'string') {
    return false;
  }

  const trimmed = value.trim();
  if (
    trimmed.length === 0 ||
    trimmed.length > USER_CONSTRAINTS.EMAIL_MAX_LENGTH ||
    /\s/.test(trimmed) ||
    CONTROL_CHARS_REGEX.test(trimmed)
  ) {
    return false;
  }

  const parts = trimmed.split('@');
  if (parts.length !== 2) {
    return false;
  }

  const [localPart, domainPart] = parts;
  if (
    !localPart ||
    localPart.length > 64 ||
    localPart.startsWith('.') ||
    localPart.endsWith('.') ||
    localPart.includes('..') ||
    !EMAIL_LOCAL_PART_REGEX.test(localPart)
  ) {
    return false;
  }

  if (
    !domainPart ||
    domainPart.length > 253 ||
    domainPart.startsWith('.') ||
    domainPart.endsWith('.') ||
    domainPart.includes('..')
  ) {
    return false;
  }

  const labels = domainPart.split('.');
  if (labels.length < 2) {
    return false;
  }

  if (!labels.every((label) => DOMAIN_LABEL_REGEX.test(label))) {
    return false;
  }

  const tld = labels[labels.length - 1];
  return TLD_REGEX.test(tld);
}

function sanitizeSerializedUser(_doc, ret) {
  delete ret.password;
  return ret;
}

/**
 * Mongoose schema for DermaGuard AI user accounts.
 *
 * Security & persistence notes for future authentication modules:
 * 1. Retrieving a password hash for login MUST explicitly opt in:
 *    `const user = await User.findOne({ email }).select('+password');`
 *    Ordinary queries exclude `password` by default (`select: false`), and
 *    document serialization (`toJSON` / `toObject`) always strips `password`.
 * 2. Mongoose document `pre('save')` middleware ONLY runs on `doc.save()` (and
 *    `Model.create()`). Query-update methods such as `findOneAndUpdate()`,
 *    `updateOne()`, and `updateMany()` bypass `save()` hooks and would store
 *    plaintext passwords if passed a raw password. Always load the document,
 *    assign `user.password = newPassword`, and call `await user.save()` when
 *    password changes are implemented in a later phase.
 */
export const userSchema = new mongoose.Schema(
  {
    name: {
      type: String,
      required: [true, 'Name is required.'],
      trim: true,
      minlength: [
        USER_CONSTRAINTS.NAME_MIN_LENGTH,
        `Name must be at least ${USER_CONSTRAINTS.NAME_MIN_LENGTH} characters long.`,
      ],
      maxlength: [
        USER_CONSTRAINTS.NAME_MAX_LENGTH,
        `Name must not exceed ${USER_CONSTRAINTS.NAME_MAX_LENGTH} characters.`,
      ],
      validate: {
        validator(value) {
          return typeof value === 'string' && !hasControlChars(value);
        },
        message: 'Name must contain valid non-control characters.',
      },
    },
    email: {
      type: String,
      required: [true, 'Email is required.'],
      trim: true,
      lowercase: true,
      maxlength: [
        USER_CONSTRAINTS.EMAIL_MAX_LENGTH,
        `Email must not exceed ${USER_CONSTRAINTS.EMAIL_MAX_LENGTH} characters.`,
      ],
      validate: {
        validator: isValidEmail,
        message: 'Please provide a valid email address.',
      },
    },
    password: {
      type: String,
      required: [true, 'Password is required.'],
      select: false,
      minlength: [
        USER_CONSTRAINTS.PASSWORD_MIN_LENGTH,
        `Password must be at least ${USER_CONSTRAINTS.PASSWORD_MIN_LENGTH} characters long.`,
      ],
      maxlength: [
        USER_CONSTRAINTS.PASSWORD_MAX_LENGTH,
        `Password must not exceed ${USER_CONSTRAINTS.PASSWORD_MAX_LENGTH} characters.`,
      ],
      validate: [
        {
          validator(value) {
            return typeof value === 'string' && value.trim().length > 0;
          },
          message: 'Password cannot be empty or whitespace only.',
        },
        {
          validator(value) {
            return typeof value === 'string' && !value.includes('\0');
          },
          message: 'Password must not contain null bytes.',
        },
        {
          validator(value) {
            return (
              typeof value === 'string' &&
              Buffer.byteLength(value, 'utf8') <= USER_CONSTRAINTS.PASSWORD_MAX_BYTES
            );
          },
          message: `Password must not exceed ${USER_CONSTRAINTS.PASSWORD_MAX_BYTES} bytes.`,
        },
      ],
    },
  },
  {
    timestamps: true,
    toJSON: {
      transform: sanitizeSerializedUser,
    },
    toObject: {
      transform: sanitizeSerializedUser,
    },
  },
);

// Enforce email uniqueness at the database level on normalized lowercase emails.
// Note: buildConnectionOptions() disables autoIndex in production, so ensure indexes
// are provisioned during deployment/bootstrap in production environments.
userSchema.index({ email: 1 }, { unique: true, name: 'idx_users_email_unique' });

userSchema.pre('save', async function hashPasswordBeforeSave() {
  if (!this.isModified('password')) {
    return;
  }

  this.password = await bcrypt.hash(this.password, BCRYPT_SALT_ROUNDS);
});

/**
 * Safely compare a plaintext candidate password against the stored bcrypt hash.
 *
 * Authentication code must explicitly select `+password` before invoking this method.
 *
 * @param {string} candidatePassword
 * @returns {Promise<boolean>}
 */
userSchema.methods.comparePassword = async function comparePassword(candidatePassword) {
  if (
    typeof candidatePassword !== 'string' ||
    candidatePassword.length === 0 ||
    candidatePassword.includes('\0')
  ) {
    return false;
  }

  // Reject candidates exceeding bcrypt's 72-byte limit so long inputs cannot match
  // via silent truncation of a 72-byte stored password.
  if (Buffer.byteLength(candidatePassword, 'utf8') > USER_CONSTRAINTS.PASSWORD_MAX_BYTES) {
    return false;
  }

  if (typeof this.password !== 'string' || this.password.length === 0) {
    throw new Error(
      'Password hash is unavailable on this User document. Explicitly select "+password" before calling comparePassword().',
    );
  }

  return bcrypt.compare(candidatePassword, this.password);
};

export const User = mongoose.models.User || mongoose.model('User', userSchema);
export default User;
