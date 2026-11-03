from django.conf import settings
from django.core.exceptions import ValidationError
from django import forms

ALLOWED_CONTENT_TYPES = {'image/jpeg', 'image/png'}
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


class FundusImageUploadForm(forms.Form):
    image = forms.ImageField(label='Upload fundus image')

    def clean_image(self):
        image = self.cleaned_data['image']

        extension = '.' + image.name.rsplit('.', 1)[-1].lower() if '.' in image.name else ''
        if extension not in ALLOWED_EXTENSIONS:
            raise ValidationError('Only JPG and PNG images are accepted.')

        content_type = getattr(image, 'content_type', None)
        if content_type not in ALLOWED_CONTENT_TYPES:
            raise ValidationError('Only JPG and PNG images are accepted.')

        if image.size > settings.MAX_UPLOAD_SIZE_BYTES:
            limit_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
            raise ValidationError(f'Image is too large - the limit is {limit_mb:.0f} MB.')

        return image
