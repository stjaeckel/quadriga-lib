% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_calc_directivity
% MEX interface test for quadriga_lib.calc_directivity.

% calc_aperture: 3GPP panel of 4 rows and 8 columns at lambda / 2, 3.5 lambda wide and 1.5 lambda high
lam = 299792458 / 3.5e9;
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [4, 8] );
assertElementsAlmostEqual( quadriga_lib.calc_aperture( bs ), [ 3.5 * lam; 1.5 * lam ], 'absolute', 1e-9 );
assertEqual( size( quadriga_lib.calc_aperture( [ bs, bs ] ) ), [ 2, 2 ] );

ant = quadriga_lib.generate_antenna('dipole');
directivity = quadriga_lib.calc_directivity(ant);
assertElementsAlmostEqual( directivity, 1.760964, 'absolute', 1e-6 );

directivity = quadriga_lib.calc_directivity(ant, [1,1]);
assertElementsAlmostEqual( directivity, [ 1.760964; 1.760964 ], 'absolute', 1e-6 );

% xpol: 2 cross-polarized isotropic elements -> 0 dBi each
ant_xp = quadriga_lib.generate_antenna('xpol');
directivity = quadriga_lib.calc_directivity(ant_xp);
assertElementsAlmostEqual( directivity, [0; 0], 'absolute', 1e-6 );

% Subset selection
directivity = quadriga_lib.calc_directivity(ant_xp, 2);
assertElementsAlmostEqual( directivity, 0, 'absolute', 1e-6 );

% Empty i_element -> all elements
directivity = quadriga_lib.calc_directivity(ant_xp, []);
assertElementsAlmostEqual( directivity, [0; 0], 'absolute', 1e-6 );

% Multi-frequency struct array (n_freq = 2)
ant_mf = [ant, ant];
directivity = quadriga_lib.calc_directivity(ant_mf);
assertElementsAlmostEqual( directivity, [1.760964, 1.760964], 'absolute', 1e-6 );

% Multi-frequency with i_element selection
directivity = quadriga_lib.calc_directivity(ant_mf, [1,1]);
assertElementsAlmostEqual( directivity, [1.760964, 1.760964; 1.760964, 1.760964], 'absolute', 1e-6 );

%% Errors

% Split mode (the arrayant fields as separate inputs) is not supported
A = real(ant.e_theta); B = imag(ant.e_theta); C = real(ant.e_phi);
D = imag(ant.e_phi); E = ant.azimuth_grid; F = ant.elevation_grid;
try
    directivity = quadriga_lib.calc_directivity( A, B, C, D, E, F );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    directivity = quadriga_lib.calc_directivity( A, B );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant'' must be an arrayant struct or struct array.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    [~] = quadriga_lib.calc_directivity( ant, 2 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''i_element'' contains an index that is out of range.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try
    [~,~] = quadriga_lib.calc_directivity( ant );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Error: i_element = 0 (1-based violation)
try
    [~] = quadriga_lib.calc_directivity( ant, 0 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = '''i_element'' cannot be 0';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Error: a single struct that is not valid names the input, without an entry number
try
    ant_bad = ant;
    ant_bad.e_phi = zeros(2, 2);
    [~] = quadriga_lib.calc_directivity( ant_bad );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant'' is not valid: Sizes of ''e_theta'' and ''e_phi'' do not match.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Error: the struct field center_freq is a scalar
try
    ant_cf = ant;
    ant_cf.center_freq = [3.5e9, 28e9];
    [~] = quadriga_lib.calc_directivity( ant_cf );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''arrayant.center_freq'' must be a scalar.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

end
