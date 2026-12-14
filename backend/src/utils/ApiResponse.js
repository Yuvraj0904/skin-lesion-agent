export class ApiResponse {
  constructor({ statusCode = 200, message = 'Success', data = null, meta = undefined }) {
    this.success = statusCode >= 200 && statusCode < 400;
    this.message = message;
    this.data = data;
    if (meta !== undefined) {
      this.meta = meta;
    }
  }
}
