//! Scene components: PbrMaterial, DirectionalLight, LocalLight, Skybox, Camera,
//! and GlobalIllumination. Sparse-set SoA, same pattern as the other stores.

mod environment;
mod gi;
mod lighting;
mod material;

pub use environment::*;
pub use gi::*;
pub use lighting::*;
pub use material::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::Entity;
    use glam::{Quat, Vec3};

    #[test]
    fn pbr_material_gpu_packing_and_hue() {
        let m = PbrMaterial {
            base_color: [0.8, 0.2, 0.1],
            metallic: 0.7,
            roughness: 0.25,
            ior: 1.6,
            specular_weight: 0.9,
            specular_tint: [1.0, 0.9, 0.8],
            anisotropy: 0.4,
            anisotropy_rotation: 0.5,
            clearcoat: 0.6,
            clearcoat_roughness: 0.1,
            clearcoat_ior: 1.5,
            sheen_color: [0.3, 0.4, 0.5],
            sheen_roughness: 0.6,
            iridescence: 0.5,
            iridescence_ior: 1.3,
            iridescence_thickness_nm: 420.0,
            subsurface: 0.2,
            subsurface_color: [0.9, 0.3, 0.2],
            emissive: [1.0, 0.5, 0.25],
            hue: 0.0,
        };
        let gpu = MaterialGpu::from(&m);
        assert_eq!(gpu.base_color, [0.8, 0.2, 0.1, 0.7]);
        assert_eq!(gpu.params, [0.25, 0.6, 0.1, 1.6]);
        assert_eq!(gpu.emissive, [1.0, 0.5, 0.25, 1.5]);
        assert_eq!(gpu.specular, [1.0, 0.9, 0.8, 0.9]);
        assert!((gpu.aniso_irid[0] - 0.4).abs() < 1e-6);
        assert!((gpu.aniso_irid[1] - 0.5_f32.to_radians()).abs() < 1e-6);
        assert_eq!((gpu.aniso_irid[2], gpu.aniso_irid[3]), (0.5, 1.3));
        assert_eq!(gpu.sheen, [0.3, 0.4, 0.5, 0.6]);
        assert_eq!(gpu.subsurface, [0.9, 0.3, 0.2, 0.2]);
        assert_eq!(gpu.extra[0], 420.0);

        let def_gpu = MaterialGpu::default();
        assert_eq!(def_gpu.params[3], PbrMaterial::default().ior);

        // Hue tests across all RGB sectors + achromatic
        assert_eq!(linear_rgb_to_hue([0.5, 0.5, 0.5]), 0.0);
        assert!(linear_rgb_to_hue([1.0, 0.0, 0.0]).abs() < 1e-4);
        assert!((linear_rgb_to_hue([0.0, 1.0, 0.0]) - 120.0).abs() < 1e-3);
        assert!((linear_rgb_to_hue([0.0, 0.0, 1.0]) - 240.0).abs() < 1e-3);
        assert!((linear_rgb_to_hue([1.0, 0.0, 1.0]) - 300.0).abs() < 1e-3);
    }

    #[test]
    fn directional_light_angles_and_stores() {
        let dir = az_el_to_dir(135.0, 30.0);
        let (az, el) = dir_to_az_el(dir);
        assert!((az - 135.0).abs() < 1e-3);
        assert!((el - 30.0).abs() < 1e-3);

        let rot = rotation_facing(dir);
        assert!((rot * Vec3::Z - dir.normalize()).length() < 1e-4);
        assert_eq!(rotation_facing(Vec3::ZERO), Quat::IDENTITY);

        let e0 = Entity {
            index: 0,
            generation: 1,
        };
        let e1 = Entity {
            index: 1,
            generation: 1,
        };

        let mut mats = PbrMaterialStore::default();
        mats.insert(e0, PbrMaterial::default());
        mats.insert(
            e1,
            PbrMaterial {
                metallic: 1.0,
                ..Default::default()
            },
        );
        assert_eq!(mats.len(), 2);
        assert_eq!(mats.get(e1).unwrap().metallic, 1.0);
        mats.remove(e0);
        assert_eq!(mats.len(), 1);
        assert!(mats.get(e0).is_none());

        let mut lights = DirectionalLightStore::default();
        lights.insert(e0, DirectionalLight::default());
        assert_eq!(lights.get(e0).unwrap().intensity, 1.0);
        lights.remove(e0);
        assert_eq!(lights.len(), 0);

        let mut skies = SkyboxStore::default();
        skies.insert(e0, Skybox::default());
        assert!(skies.get(e0).unwrap().enabled);

        let mut cams = CameraStore::default();
        cams.insert(e0, Camera::default());
        assert_eq!(cams.get(e0).unwrap().fov_y_deg, 90.0);

        let mut gis = GlobalIlluminationStore::default();
        gis.insert(e0, GlobalIllumination::default());
        assert!(gis.get(e0).unwrap().enabled);

        let ls = LightSnapshot::default();
        assert_eq!(ls.intensity, 0.0);
    }
}
