import { CatalogDetail, catalogMetadata } from '@/components/CatalogPage';

type Props = Parameters<typeof catalogMetadata>[1];

export function generateMetadata(props: Props) {
  return catalogMetadata('series', props);
}

export default function Page(props: Props) {
  return <CatalogDetail kind="series" {...props} />;
}
